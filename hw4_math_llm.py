"""
UCU AI 2026 - Homework 4: Gemma-3-4B / MamayLM-4B on Ukrainian grade-5 math word problems.

All logic lives here; `hw4_math_llm_notebook.ipynb` only calls these functions (Google Colab, T4).
Every GPU stage writes its progress to Google Drive and resumes from it after a disconnect.

Why Unsloth for everything: T4 has no bfloat16, and Gemma 3 overflows in float16 in vLLM / plain
transformers (empty or garbled outputs). Unsloth patches Gemma 3 for float16, and one library for
inference and training keeps a single notebook free of version conflicts.

Sections
    0. Config and paths
    1. Data and the fixed validation split
    2. Prompts
    3. Answer parsing and the canonical format
    4. Tool use: running the code written by the model
    5. Models and batched generation
    6. Runs: generate -> score -> metrics (resumable)
    7. Results tables and error analysis
    8. Teacher data (Qwen3-4B) for SFT
    9. LoRA SFT
    10. Hugging Face upload
    11. Submission
"""
from __future__ import annotations

import gc
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
MAX_SEQ_LEN = 2048
MODEL_IDS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen3": "Qwen/Qwen3-4B",  # teacher only: never used to answer val/test problems
}
STRATEGIES = {  # strategy -> (answer source, max new tokens)
    "zero_shot": ("text", 48),
    "cot": ("text", 768),
    "few_shot": ("text", 768),
    "tool": ("code", 768),
}
GEMMA_SAMPLING = dict(temperature=0.7, top_p=0.95, top_k=64)
QWEN_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20)  # Qwen3 non-thinking recommendation


# =============================================================================
# 0. Config and paths
# =============================================================================
@dataclass
class Paths:
    root: Path

    def __post_init__(self):
        self.root = Path(self.root)
        self.data = self.root / "data"
        self.runs = self.root / "runs"
        self.sft_data = self.root / "sft_data"
        self.adapters = self.root / "adapters"
        self.submissions = self.root / "submissions"
        self.figures = self.root / "figures"
        for p in (self.runs, self.sft_data, self.adapters, self.submissions, self.figures):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class Context:
    """Everything a run needs besides the data: passed to the run functions as one object."""
    paths: Paths
    shots: dict
    batch_size: int = 16
    load_in_4bit: bool = False


def describe_environment() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB | torch {torch.__version__}")
        else:
            print("No GPU: only scoring of saved runs will work")
    except ImportError:
        print("torch is not installed")


# =============================================================================
# 1. Data and the fixed validation split
# =============================================================================
def load_data(paths: Paths):
    train = pd.read_csv(paths.data / "train.csv", dtype={"id": str, "answer": str})
    test = pd.read_csv(paths.data / "test.csv", dtype={"id": str})
    sample = pd.read_csv(paths.data / "sample_submission.csv", dtype=str)
    train["answer"] = train["answer"].str.strip()
    return train, test, sample


def get_val_split(train: pd.DataFrame, paths: Paths, frac: float = 0.2):
    """Fixed split stratified by skill; ids are saved once and reused by every run."""
    f = paths.data / "val_ids.csv"
    if f.exists():
        val_ids = set(pd.read_csv(f, dtype=str)["id"])
    else:
        from sklearn.model_selection import train_test_split

        _, val = train_test_split(train, test_size=frac, stratify=train["skill"], random_state=SEED)
        val[["id"]].to_csv(f, index=False)
        val_ids = set(val["id"])
    is_val = train["id"].isin(val_ids)
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)


def answer_format(statement: str) -> str:
    """Form of a non-integer answer in this dataset: decimal if the statement contains a decimal
    number (e.g. 11,23), otherwise a fraction a/b (holds for all 160 non-integer answers in train).
    Only used to write the model's own number (0.5 vs 1/2); it never computes an answer."""
    return "dec" if re.search(r"\d,\d", statement) else "frac"


def data_overview(train, fit, val, test) -> pd.DataFrame:
    print(f"train {len(train)} = fit {len(fit)} + val {len(val)} | test {len(test)}")
    tab = pd.DataFrame({
        "title": train.groupby("skill")["skill_title"].first(),
        "fit": fit["skill"].value_counts(),
        "val": val["skill"].value_counts(),
        "test": test["skill"].value_counts(),
        "non_int_answers": (~train["answer"].str.fullmatch(r"-?\d+")).groupby(train["skill"]).sum(),
    })
    return tab.fillna({"fit": 0, "val": 0, "test": 0}).astype({"fit": int, "val": int, "test": int})


# =============================================================================
# 2. Prompts
# =============================================================================
FORMAT_RULES = ("Якщо відповідь неціла: коли в умові є десяткові дроби, запиши її десятковим дробом "
                "через крапку (17.7), інакше — звичайним нескоротним дробом a/b (9/10). "
                "Без одиниць вимірювання.")

PROMPTS = {
    "zero_shot": ("Розв'яжи задачу. Не пиши розв'язання — лише один рядок у форматі "
                  "«Відповідь: <число>». {rules}\n\nЗадача: {statement}"),
    "cot": ("Розв'яжи задачу крок за кроком. В останньому рядку напиши «Відповідь: <число>». "
            "{rules}\n\nЗадача: {statement}"),
    "tool": ("Розв'яжи задачу за допомогою Python. Спочатку коротко (2–4 речення) опиши план "
             "розв'язання, потім напиши один блок коду ```python```, який обчислює відповідь і "
             "записує її у змінну answer. Десяткові дроби пиши в коді через крапку (9.6). "
             "Fraction використовуй лише для звичайних дробів, наприклад Fraction(3, 4). "
             "Доступні math (math.gcd, math.lcm, math.sqrt) і round(x, n) для округлення. "
             "Нічого не виводь через print.\n\nЗадача: {statement}"),
}
PROMPTS["few_shot"] = PROMPTS["cot"]


def build_shots(fit: pd.DataFrame, k: int = 3) -> dict:
    """Skill -> k fixed examples from the fit part of train (never from val)."""
    return {s: g.sample(min(k, len(g)), random_state=SEED).to_dict("records")
            for s, g in fit.groupby("skill")}


def _shot_answer(ex: dict) -> str:
    steps = ex.get("steps")
    head = f"Проміжні результати: {steps}\n" if isinstance(steps, str) and steps.strip() else ""
    return f"{head}Відповідь: {ex['answer']}"


def build_messages(strategy: str, row: dict, shots: dict | None = None) -> list[tuple[str, str]]:
    def user(statement):
        return PROMPTS[strategy].format(rules=FORMAT_RULES, statement=statement)

    msgs = []
    if strategy == "few_shot":
        for ex in (shots or {}).get(row["skill"], []):
            msgs += [("user", user(ex["statement"])), ("assistant", _shot_answer(ex))]
    msgs.append(("user", user(row["statement"])))
    return msgs


# =============================================================================
# 3. Answer parsing and the canonical format
# =============================================================================
_NUM_PATTERNS = [  # (regex, kind); the earliest and then the longest match wins
    (re.compile(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)"), "mixed"),
    (re.compile(r"(-?\d+)\s*/\s*(\d+)"), "frac"),
    (re.compile(r"-?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?"), "num"),
    (re.compile(r"-?\d+(?:[.,]\d+)?"), "num"),
]
_ANSWER_RE = re.compile(r"відповідь\s*[:：]\s*(.+)", re.IGNORECASE)


def _clean(s: str) -> str:
    s = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    return re.sub(r"[*$\\]|\\[()\[\]]", " ", s).replace("−", "-").replace("÷", "/")


def _to_number(m: re.Match, kind: str):
    if kind == "mixed":
        whole, num, den = (int(g) for g in m.groups())
        if den == 0:
            return None
        frac = Fraction(num, den)
        return (whole - frac if whole < 0 else whole + frac), "frac"
    if kind == "frac":
        num, den = (int(g) for g in m.groups())
        return (Fraction(num, den), "frac") if den else None
    s = re.sub(r"[ \u00a0\u202f]", "", m.group(0)).replace(",", ".")
    return Fraction(s), ("dec" if "." in s else "int")


def parse_number(s: str, last: bool = False):
    """First (or last) number in s -> (Fraction, kind) with kind in int / dec / frac; None if none."""
    s = _clean(s)
    found = [(m.start(), -len(m.group(0)), m, kind) for rx, kind in _NUM_PATTERNS for m in rx.finditer(s)]
    if not found:
        return None
    if last:  # the match that ends last, the longest among those
        found.sort(key=lambda t: (t[2].end(), -t[1]))
        found = found[::-1]
    else:
        found.sort(key=lambda t: (t[0], t[1]))
    return _to_number(found[0][2], found[0][3])


def parse_text_answer(text: str, last_number: bool = True):
    """Number after the last «Відповідь:»; otherwise (if last_number) the last number in the text."""
    hits = _ANSWER_RE.findall(text)
    if hits:
        parsed = parse_number(hits[-1].strip().splitlines()[0])
        if parsed:
            return parsed
    return parse_number(text, last=True) if last_number else None


def to_decimal_str(v: Fraction) -> str | None:
    """Exact decimal string of v without trailing zeros; None if v is not a finite decimal."""
    d, k2, k5 = v.denominator, 0, 0
    while d % 2 == 0:
        d, k2 = d // 2, k2 + 1
    while d % 5 == 0:
        d, k5 = d // 5, k5 + 1
    if d != 1:
        return None
    k = max(k2, k5)
    n = v.numerator * 10**k // v.denominator
    sign, digits = ("-" if n < 0 else ""), str(abs(n)).rjust(k + 1, "0")
    if k == 0:
        return sign + digits
    return sign + (digits[:-k] + "." + digits[-k:]).rstrip("0").rstrip(".")


def canonical(value: Fraction, kind: str, target: str | None = None) -> str:
    """Canonical format: 1220 / 17.7 / 9/10. target ('dec' / 'frac'), if given, overrides kind."""
    if value.denominator == 1:
        return str(value.numerator)
    if (target or kind) == "dec":
        s = to_decimal_str(value)
        if s is not None:
            return s
    return f"{value.numerator}/{value.denominator}"


# =============================================================================
# 4. Tool use: running the code written by the model
# =============================================================================
CODE_PRELUDE = '''
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP
import math

def round(x, ndigits=None):
    """School rounding (half up), unlike Python's built-in banker's rounding."""
    d = Decimal(x.numerator) / Decimal(x.denominator) if isinstance(x, Fraction) else Decimal(str(x))
    if ndigits is None:
        return int(d.quantize(Decimal(1), rounding=ROUND_HALF_UP))
    return d.quantize(Decimal(1).scaleb(-ndigits), rounding=ROUND_HALF_UP)

import fractions as _fractions
_fractions.gcd = math.gcd  # removed from Python 3.9, models still use it
_before = set(globals())
'''
CODE_EPILOGUE = '''
if "answer" not in globals():  # the result was stored under another name: take the last new number
    _new = [k for k in globals() if k not in _before and not k.startswith("_")
            and isinstance(globals()[k], (int, float, Fraction, Decimal)) and not isinstance(globals()[k], bool)]
    if _new:
        answer = globals()[_new[-1]]
if "answer" in globals():
    _a = answer
    if isinstance(_a, (float, Decimal, Fraction)):  # 10.060000000000002 -> 503/50, 3.3333333333 -> 10/3
        _f = Fraction(_a)
        _g = _f.limit_denominator(10**6)
        _a = _g if abs(_g - _f) <= Fraction(1, 10**9) * max(1, abs(_f)) else _f
    if isinstance(_a, Fraction):
        print(_a.numerator if _a.denominator == 1 else f"{_a.numerator}/{_a.denominator}")
    else:
        print(_a)
'''

_CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_OPEN_CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*)$", re.DOTALL)


def extract_code(text: str) -> str | None:
    blocks = _CODE_RE.findall(text)
    if blocks:
        return blocks[-1]
    m = _OPEN_CODE_RE.search(text)  # generation stopped before the closing ```
    return m.group(1) if m else None


def run_code(code: str, timeout: float = 10.0) -> str | None:
    """Run model code in a separate Python process; returns the last printed line or None."""
    try:
        res = subprocess.run([sys.executable, "-I", "-c", CODE_PRELUDE + code + CODE_EPILOGUE],
                             capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None
    lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip()]
    return lines[-1] if res.returncode == 0 and lines else None


def run_codes(codes: list[str | None], workers: int = 8) -> list[str | None]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda c: run_code(c) if c else None, codes))


# =============================================================================
# 5. Models and batched generation
# =============================================================================
_LOADED = {"key": None, "model": None, "tok": None}


def resolve_model(key: str, paths: Paths) -> str:
    """Base model id, or the saved LoRA adapter for a fine-tuned model name."""
    return MODEL_IDS.get(key) or str(paths.adapters / key / "final")


def is_gemma(model) -> bool:
    return model.config.model_type.startswith("gemma")


def unload_model() -> None:
    _LOADED.update(key=None, model=None, tok=None)
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


def load_model(key: str, paths: Paths, load_in_4bit: bool = False):
    """Loads a model once and keeps it until a different one is requested."""
    if _LOADED["key"] == (key, load_in_4bit):
        return _LOADED["model"], _LOADED["tok"]
    unload_model()
    import unsloth  # noqa: F401  (must be imported before transformers)

    from unsloth import FastModel
    model, tok = FastModel.from_pretrained(model_name=resolve_model(key, paths),
                                           max_seq_length=MAX_SEQ_LEN, load_in_4bit=load_in_4bit)
    if is_gemma(model):
        from unsloth.chat_templates import get_chat_template

        tok = get_chat_template(tok, chat_template="gemma-3")
    FastModel.for_inference(model)
    _LOADED.update(key=(key, load_in_4bit), model=model, tok=tok)
    return model, tok


def render_prompt(tok, messages: list[tuple[str, str]], gemma: bool) -> str:
    msgs = [{"role": r, "content": [{"type": "text", "text": t}] if gemma else t} for r, t in messages]
    extra = {} if gemma else {"enable_thinking": False}  # Qwen3: no thinking mode
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra)


def generate(model, tok, texts: list[str], max_new_tokens: int, n: int = 1,
             sampling: dict | None = None) -> list[list[str]]:
    """Greedy (n=1) or sampled generation for a batch; returns n outputs per prompt."""
    import torch

    tt = getattr(tok, "tokenizer", tok)  # Gemma 3 returns a processor
    tt.padding_side = "left"
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    enc = tt(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    if n > 1:
        kw = dict(do_sample=True, num_return_sequences=n, **(sampling or GEMMA_SAMPLING))
    else:
        kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tt.pad_token_id, **kw)
    dec = tt.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [dec[i * n:(i + 1) * n] for i in range(len(texts))]


# =============================================================================
# 6. Runs: generate -> score -> metrics (resumable)
# =============================================================================
@dataclass
class RunSpec:
    model: str            # key of MODEL_IDS or the name of a fine-tuned adapter
    strategy: str         # zero_shot | cot | few_shot | tool
    split: str = "val"    # val | test | teacher
    n_samples: int = 1    # >1: sampling + majority vote (self-consistency)
    sampling: dict = field(default_factory=lambda: dict(GEMMA_SAMPLING))

    @property
    def name(self) -> str:
        sc = f"__sc{self.n_samples}" if self.n_samples > 1 else ""
        return f"{self.split}__{self.model}__{self.strategy}{sc}"


def read_generations(gen_file: Path) -> dict:
    gens = {}
    if gen_file.exists():
        with open(gen_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    gens[rec["id"]] = rec["outputs"]
    return gens


def run_generation(spec: RunSpec, df: pd.DataFrame, ctx: Context) -> Path:
    """Generates outputs for the rows of df not yet in generations.jsonl (appends after each batch)."""
    from tqdm.auto import tqdm

    run_dir = ctx.paths.runs / spec.name
    run_dir.mkdir(parents=True, exist_ok=True)
    gen_file = run_dir / "generations.jsonl"
    (run_dir / "config.json").write_text(json.dumps(asdict(spec), ensure_ascii=False, indent=1))
    done = read_generations(gen_file)
    todo = df[~df["id"].isin(done)].to_dict("records")
    if not todo:
        return gen_file
    print(f"{spec.name}: {len(done)} done, generating {len(todo)}")
    model, tok = load_model(spec.model, ctx.paths, ctx.load_in_4bit)
    gemma = is_gemma(model)
    texts = [render_prompt(tok, build_messages(spec.strategy, r, ctx.shots), gemma) for r in todo]
    order = np.argsort([len(t) for t in texts])  # similar lengths in a batch -> less padding
    bs = max(1, ctx.batch_size // spec.n_samples)
    max_new = STRATEGIES[spec.strategy][1]
    with open(gen_file, "a", encoding="utf-8") as f:
        for start in tqdm(range(0, len(order), bs), desc=spec.name):
            idx = order[start:start + bs]
            outs = generate(model, tok, [texts[i] for i in idx], max_new, spec.n_samples, spec.sampling)
            for i, o in zip(idx, outs):
                f.write(json.dumps({"id": todo[i]["id"], "outputs": o}, ensure_ascii=False) + "\n")
            f.flush()
    return gen_file


def answers_for_outputs(outputs: list[list[str]], strategy: str, statements: list[str]):
    """For every problem and every sample: (canonical answer, answer in the model's own format)."""
    flat = [(i, o) for i, outs in enumerate(outputs) for o in outs]
    parsed = [None] * len(flat)
    is_code = STRATEGIES[strategy][0] == "code"
    if is_code:
        results = run_codes([extract_code(o) for _, o in flat])
        parsed = [parse_number(r) if r else None for r in results]
    # fallback: «Відповідь:»; for text strategies also the last number of the text
    parsed = [p or parse_text_answer(o, last_number=not is_code) for p, (_, o) in zip(parsed, flat)]
    res = [[] for _ in outputs]
    for (i, _), p in zip(flat, parsed):
        res[i].append((canonical(*p, answer_format(statements[i])), canonical(*p)) if p else (None, None))
    return res


def majority(answers: list[str | None]) -> str | None:
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = Counter(valid)
    best = max(counts.values())
    return next(a for a in valid if counts[a] == best)  # tie -> the earliest sample


def score_run(spec: RunSpec, df: pd.DataFrame, ctx: Context):
    """Parses saved generations -> preds.csv (+ metrics.json if df has gold answers). CPU only."""
    run_dir = ctx.paths.runs / spec.name
    gens = read_generations(run_dir / "generations.jsonl")
    df = df[df["id"].isin(gens)].reset_index(drop=True)
    outputs = [gens[i] for i in df["id"]]
    ans = answers_for_outputs(outputs, spec.strategy, df["statement"].tolist())
    preds = pd.DataFrame({
        "id": df["id"], "skill": df["skill"],
        "pred": [majority([a for a, _ in s]) for s in ans],
        "pred_raw": [majority([r for _, r in s]) for s in ans],
        "n_valid": [sum(a is not None for a, _ in s) for s in ans],
        "output": [o[0] for o in outputs],
    })
    metrics = None
    if "answer" in df:
        preds.insert(2, "gold", df["answer"])
        preds["correct"] = preds["pred"] == preds["gold"]
        metrics = {
            "run": spec.name, "model": spec.model, "strategy": spec.strategy,
            "n_samples": spec.n_samples, "n": len(preds),
            "acc": round(float(preds["correct"].mean()), 4),
            "acc_model_fmt": round(float((preds["pred_raw"] == preds["gold"]).mean()), 4),
            "no_answer": round(float(preds["pred"].isna().mean()), 4),
            "avg_output_chars": int(preds["output"].str.len().mean()),
        }
        (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1))
    preds.to_csv(run_dir / "preds.csv", index=False)
    return preds, metrics


def run_or_load(spec: RunSpec, df: pd.DataFrame, ctx: Context, run: bool):
    """run=True: generate the missing rows, then score. run=False: score what is saved (if anything)."""
    gen_file = ctx.paths.runs / spec.name / "generations.jsonl"
    if run:
        run_generation(spec, df, ctx)
    elif not gen_file.exists():
        return None, None
    preds, metrics = score_run(spec, df, ctx)
    if metrics:
        print(f"{spec.name}: acc {metrics['acc']:.3f} on {metrics['n']} rows")
    return preds, metrics


# =============================================================================
# 7. Results tables and error analysis
# =============================================================================
def summary_table(paths: Paths, split: str = "val") -> pd.DataFrame:
    rows = [json.loads(f.read_text()) for f in sorted(paths.runs.glob(f"{split}__*/metrics.json"))]
    if not rows:
        print(f"no saved {split} runs in {paths.runs}")
        return pd.DataFrame(columns=["run", "model", "strategy", "n_samples", "n", "acc",
                                     "acc_model_fmt", "no_answer", "avg_output_chars"])
    return pd.DataFrame(rows).sort_values("acc", ascending=False).reset_index(drop=True)


def per_skill_table(paths: Paths, run_names: list[str]) -> pd.DataFrame:
    cols = {}
    for name in run_names:
        f = paths.runs / name / "preds.csv"
        if f.exists():
            p = pd.read_csv(f, dtype=str)
            cols[name.split("__", 1)[1]] = (p["correct"] == "True").groupby(p["skill"]).mean()
    return pd.DataFrame(cols).round(3)


def plot_per_skill(table: pd.DataFrame, out: Path | None = None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1.2 * len(table.columns) + 3, 0.32 * len(table) + 1.5))
    im = ax.imshow(table.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(table)), table.index, fontsize=8)
    for (i, j), v in np.ndenumerate(table.values):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title("Validation accuracy by skill")
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150)
    return fig


def typical_error_answers(cell) -> set[str]:
    """Wrong answers listed in typical_errors (JSON list/dict or text), in canonical form."""
    if not isinstance(cell, str) or not cell.strip():
        return set()
    try:
        data = json.loads(cell)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict):
        data = [data] if any(k in data for k in ("answer", "wrong_answer", "value")) else list(data)
    if isinstance(data, list):
        items = []
        for d in data:
            if isinstance(d, dict):
                d = d.get("answer", d.get("wrong_answer", d.get("value", next(iter(d.values()), ""))))
            items.append(str(d))
    else:  # free text: the number at the start of every line / ';'-separated part
        items = re.split(r"[;\n]", cell)
    out = set()
    for it in items:
        p = parse_number(it)
        if p:
            out |= {canonical(*p), canonical(p[0], "dec"), canonical(p[0], "frac")}
    return out


def error_breakdown(preds: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Wrong answers by type: no answer / a listed typical error / other; per skill."""
    wrong = preds[~preds["correct"]].merge(df[["id", "typical_errors"]], on="id", how="left")
    wrong["type"] = np.where(
        wrong["pred"].isna(), "no answer",
        np.where([p in typical_error_answers(t) for p, t in zip(wrong["pred"], wrong["typical_errors"])],
                 "typical error", "other"))
    tab = pd.crosstab(wrong["skill"], wrong["type"])
    tab["total_wrong"] = tab.sum(axis=1)
    tab["n"] = preds["skill"].value_counts().reindex(tab.index)
    return tab.sort_values("total_wrong", ascending=False)


def show_errors(preds: pd.DataFrame, df: pd.DataFrame, n: int = 5, skill: str | None = None,
                max_chars: int = 400) -> None:
    wrong = preds[~preds["correct"]]
    if skill:
        wrong = wrong[wrong["skill"] == skill]
    wrong = wrong.sample(min(n, len(wrong)), random_state=SEED).merge(df[["id", "statement"]], on="id")
    for r in wrong.itertuples():
        print(f"[{r.skill}] gold={r.gold} pred={r.pred}\n  {r.statement[:max_chars]}")
        print("  ...", str(r.output)[-max_chars:].replace("\n", "\n  "), "\n")


# =============================================================================
# 8. Teacher data (Qwen3-4B) for SFT
# =============================================================================
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def build_teacher_data(fit: pd.DataFrame, ctx: Context, run: bool, n_samples: int = 4,
                       max_per_problem: int = 2, out_name: str = "sft_tool.jsonl"):
    """Qwen3 solves the fit part of train with the tool prompt; only solutions whose executed
    answer equals the gold answer are kept (up to max_per_problem different ones per problem)."""
    spec = RunSpec("qwen3", "tool", split="teacher", n_samples=n_samples, sampling=dict(QWEN_SAMPLING))
    if run:
        run_generation(spec, fit, ctx)
        unload_model()
    gens = read_generations(ctx.paths.runs / spec.name / "generations.jsonl")
    if not gens:
        print("No teacher generations yet")
        return None
    fit = fit[fit["id"].isin(gens)].reset_index(drop=True)
    outputs = [gens[i] for i in fit["id"]]
    ans = answers_for_outputs(outputs, "tool", fit["statement"].tolist())
    rows = []
    for r, outs, a in zip(fit.to_dict("records"), outputs, ans):
        kept, seen = 0, set()
        prompt = build_messages("tool", r)[-1][1]
        for o, (pred, _) in zip(outs, a):
            o = re.sub(r"<think>.*?</think>", "", o, flags=re.DOTALL).strip()
            code = extract_code(o)
            if pred != r["answer"] or not code or _CJK_RE.search(o) or code in seen:
                continue
            seen.add(code)
            rows.append({"id": r["id"], "skill": r["skill"], "prompt": prompt, "response": o})
            kept += 1
            if kept == max_per_problem:
                break
    sft = pd.DataFrame(rows)
    sft.to_json(ctx.paths.sft_data / out_name, orient="records", lines=True, force_ascii=False)
    covered = fit["id"].isin(sft["id"]) if len(sft) else pd.Series(False, index=fit.index)
    print(f"teacher: {len(sft)} solutions for {covered.sum()}/{len(fit)} problems "
          f"({covered.mean():.1%})")
    return sft


def teacher_coverage(fit: pd.DataFrame, sft: pd.DataFrame) -> pd.DataFrame:
    """Share of fit problems per skill with at least one verified teacher solution."""
    covered = fit["id"].isin(sft["id"])
    return covered.groupby(fit["skill"]).mean().round(3).sort_values().to_frame("covered")


# =============================================================================
# 9. LoRA SFT
# =============================================================================
@dataclass
class SFTSettings:
    base: str = "mamay"
    name: str = "mamay_sft_v1"
    data_file: str = "sft_tool.jsonl"
    epochs: int = 2
    lr: float = 2e-4
    r: int = 16
    alpha: int = 16
    batch: int = 2
    grad_accum: int = 8
    save_steps: int = 25   # checkpoint on Drive every N optimizer steps -> resume after a disconnect


def train_sft(cfg: SFTSettings, ctx: Context) -> Path:
    """QLoRA SFT on verified teacher solutions; loss only on the model's response.
    Resumes from the last checkpoint; skips training if the final adapter already exists."""
    out_dir = ctx.paths.adapters / cfg.name
    final, ckpt_dir = out_dir / "final", out_dir / "checkpoints"
    if (final / "adapter_config.json").exists():
        print(f"{cfg.name}: already trained -> {final}")
        return final
    unload_model()
    import unsloth  # noqa: F401
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import Dataset
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    model, tok = FastModel.from_pretrained(model_name=MODEL_IDS[cfg.base], max_seq_length=MAX_SEQ_LEN,
                                           load_in_4bit=True)
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=0, bias="none", random_state=SEED)
    tok = get_chat_template(tok, chat_template="gemma-3")
    rows = pd.read_json(ctx.paths.sft_data / cfg.data_file, lines=True)
    texts = [tok.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": p}]},
         {"role": "assistant", "content": [{"type": "text", "text": r}]}],
        tokenize=False, add_generation_prompt=False).removeprefix("<bos>")
        for p, r in zip(rows["prompt"], rows["response"])]
    ds = Dataset.from_dict({"text": texts}).shuffle(seed=SEED)
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=SFTConfig(
        dataset_text_field="text", per_device_train_batch_size=cfg.batch,
        gradient_accumulation_steps=cfg.grad_accum, num_train_epochs=cfg.epochs, warmup_steps=10,
        learning_rate=cfg.lr, logging_steps=5, optim="adamw_8bit", weight_decay=0.001,
        lr_scheduler_type="linear", seed=SEED, output_dir=str(ckpt_dir), save_strategy="steps",
        save_steps=cfg.save_steps, save_total_limit=2, report_to="none"))
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                      response_part="<start_of_turn>model\n")
    last = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
    if last:
        print(f"resuming from {last}")
    stats = trainer.train(resume_from_checkpoint=last)
    model.save_pretrained(str(final))
    tok.save_pretrained(str(final))
    pd.DataFrame(trainer.state.log_history).to_csv(out_dir / "log_history.csv", index=False)
    info = {**asdict(cfg), "base_id": MODEL_IDS[cfg.base], "n_examples": len(ds),
            "train_runtime_min": round(stats.metrics["train_runtime"] / 60, 1),
            "train_loss": round(stats.metrics["train_loss"], 4)}
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=1))
    del model, tok, trainer
    unload_model()
    return final


def plot_train_loss(paths: Paths, name: str):
    import matplotlib.pyplot as plt

    f = paths.adapters / name / "log_history.csv"
    if not f.exists():
        return None
    log = pd.read_csv(f).dropna(subset=["loss"])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(log["step"], log["loss"])
    ax.set(xlabel="step", ylabel="train loss", title=name)
    fig.tight_layout()
    return fig


# =============================================================================
# 10. Hugging Face upload
# =============================================================================
def model_card(cfg: SFTSettings, ctx: Context, val_acc: float | None, base_acc: float | None) -> str:
    info_f = ctx.paths.adapters / cfg.name / "train_info.json"
    info = json.loads(info_f.read_text()) if info_f.exists() else {}
    acc = lambda a: f"{a:.1%}" if a is not None else "n/a"  # noqa: E731
    return f"""---
base_model: {MODEL_IDS[cfg.base]}
library_name: peft
language: [uk]
license: gemma
tags: [lora, unsloth, math, ukrainian]
---
# {cfg.name}

LoRA adapter for `{MODEL_IDS[cfg.base]}` that solves Ukrainian grade-5 math word problems
(UCU AI 2026, Homework 4). The model writes a short plan and Python code; the code is executed and
the value of `answer` is the prediction.

## Training data
{info.get('n_examples', 'n/a')} solutions generated by `{MODEL_IDS['qwen3']}` (non-thinking mode) for
problems of the training split of the homework dataset (validation problems excluded). Up to 4 samples
per problem; a solution was kept only if its executed answer equals the reference answer.

## Training setup
QLoRA (4-bit base) with Unsloth + TRL SFTTrainer, loss on responses only; r={cfg.r}, alpha={cfg.alpha},
lr={cfg.lr}, {cfg.epochs} epochs, effective batch {cfg.batch * cfg.grad_accum}, Tesla T4.

## Validation accuracy (fixed split of 20% of train, stratified by skill)
| model | accuracy |
|---|---|
| base model, same tool prompt | {acc(base_acc)} |
| this adapter | {acc(val_acc)} |
"""


def upload_to_hf(adapter_dir: Path, repo_id: str, card: str, private: bool = False) -> str:
    from huggingface_hub import HfApi

    api = HfApi()  # token from the HF_TOKEN environment variable
    api.create_repo(repo_id, exist_ok=True, private=private)
    (Path(adapter_dir) / "README.md").write_text(card, encoding="utf-8")
    api.upload_folder(folder_path=str(adapter_dir), repo_id=repo_id)
    return f"https://huggingface.co/{repo_id}"


# =============================================================================
# 11. Submission
# =============================================================================
CANON_RE = re.compile(r"-?\d+(\.\d*[1-9])?|-?\d+/\d+")


def check_submission(sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    assert list(sub.columns) == ["id", "answer"], sub.columns
    assert len(sub) == len(sample) and sub["id"].tolist() == sample["id"].tolist(), "ids / order differ"
    bad = ~sub["answer"].astype(str).str.fullmatch(CANON_RE.pattern)
    assert not bad.any(), f"{bad.sum()} answers not in the canonical format: {sub[bad].head()}"


def make_submission(spec: RunSpec, test: pd.DataFrame, sample: pd.DataFrame, ctx: Context,
                    run: bool) -> pd.DataFrame | None:
    preds, _ = run_or_load(spec, test, ctx, run)
    if preds is None:
        print("No test generations yet")
        return None
    sub = sample[["id"]].merge(preds[["id", "pred"]], on="id", how="left")
    missing = sub["pred"].isna().sum()
    sub = sub.assign(answer=sub["pred"].fillna("0"))[["id", "answer"]]
    check_submission(sub, sample)
    out = ctx.paths.submissions / f"{spec.name.removeprefix('test__')}.csv"
    sub.to_csv(out, index=False)
    print(f"saved {out} | rows without an answer (written as 0): {missing}")
    return sub
