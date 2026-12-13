---
title: Homework 4 -- Gemma-3-4B with a Python tool for grade-5 math problems
author: Bohdan Pavlunyshyn
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Data and validation

20% of `train.csv` were held, stratified by skill (seed 42): 306 problems for validation and 1220 for training (the fit part). All comparisons below use these 306 problems.

Non-integer answers occur in only 4 skills (D-ADD, D-SUB, D-MUL10, F-MIXED), and all 160 such answers in train follow one rule: if the statement contains a decimal number, the answer is a decimal; otherwise it is a fraction `a/b`. For example, `207 : 10` has the answer `207/10`, while `7,154 : 1000` has `0.007154` (problem statements use a decimal comma, as in Ukrainian). The rule only changes notation; it computes nothing. In the tables, `acc` uses the rule and `acc_model_fmt` keeps the form the model chose. For tool runs the code executor turns every non-integer result into a fraction, so there `acc_model_fmt` shows the accuracy that would result if all non-integer answers were written as `a/b`.

## Environment

Everything ran in Google Colab on a T4 with Unsloth. The T4 does not support bfloat16 and Gemma 3 overflows in float16, so in 16-bit mode Unsloth switches it to float32. The model then takes about 17 GB and does not fit on the T4, so I loaded the weights in 4 bits. With the old zero-shot prompt, MamayLM scored 69.3% in float32 and 68.3% in 4 bits, so the accuracy drop is small. Decoding is greedy.

## Prompting

For both models I compared three strategies: zero-shot (only the line "Відповідь: …", i.e. "Answer: …"), CoT (step-by-step solution ending with "Відповідь: …") and tool, where the model writes a short plan and a code block that stores the result in `answer`. The code runs in a separate process. Results are in Table A1: Gemma scored 66.3 / 86.9 / 89.2% and MamayLM 69.3 / 84.6 / 79.7% (zero-shot / CoT / tool).

MamayLM with CoT is close to the reference result (84.6% vs 84.3%). Gemma with tool is the best setup without fine-tuning. MamayLM is worse with tool than with CoT; among other things, it writes decimal numbers in code incorrectly (see error analysis). The format rule added 1.3 percentage points to zero-shot and CoT for both models.

**Iterations:**

1. The first CoT prompt asked the model to add and subtract digit by digit. MamayLM subtracted the integer and fractional parts separately, e.g. `23,15 − 16,6` became `7,9`. Accuracy was 69.3%, the same as zero-shot. Without this instruction it rose to 84.6%.
2. The first tool prompt required the type of `answer` to match the answer form (`int`, `Decimal` or `Fraction`). MamayLM used `Decimal` even for integers and called `Decimal.is_integer()`, which does not exist. Result: 69.6%.
3. Changes to the code executor raised accuracy on the same outputs to 74.5%. A float or `Decimal` result is now converted to the closest fraction with a denominator up to 10^6, and when the code fails, the last number in the code text is no longer taken as the answer.
4. A prompt without type requirements gave 74.2%: the model wrote things like `Fraction(9.6)`.
5. The final prompt asks for decimals with a dot, `Fraction` only for common fractions, and `math.gcd` / `math.lcm` for GCD and LCM. If `answer` is missing, the executor takes the last numeric variable, and when the code fails it only looks for a "Відповідь:" line. Result: 79.7% for MamayLM and 89.2% for Gemma.

Few-shot and self-consistency are implemented but I did not run them.

## Error analysis

Per-skill accuracy for all runs is in Fig. A1. I analyzed the 62 errors of MamayLM with tool in detail, comparing them with the `typical_errors` column (typical wrong answers from `train.csv`). In division with remainder the model failed 8 of 12 problems, and all 8 answers are typical errors: it returned the remainder when the question asked for the quotient. In addition/subtraction equations it failed 6 of 12, 5 of them typical: for `x − 80 = 266` it computed `266 − 80`. In decimal addition it failed 7 of 11 because it wrote the numbers in code incorrectly: `8,3` became `Fraction(8, 3)`, or the result was truncated with `int()`. With CoT, MamayLM had the lowest accuracy in rounding (25%) and reducing fractions (45.5%). Code does not fix mistakes in the logic of equations.

## Fine-tuning

Gemma was fine-tuned by distillation from Qwen3-4B (97.5% accuracy from references). In non-thinking mode (temperature 0.7, top_p 0.8, top_k 20), Qwen3 attempted the 1220 fit problems with the same tool prompt, 4 samples per problem. A solution was kept if its executed code gave the correct answer, with up to two different solutions per problem. This gave 2218 solutions for 1215 of the 1220 problems. Qwen3 never saw validation problems.

On this data I trained a LoRA adapter for Gemma-3-4B (QLoRA with Unsloth and TRL `SFTTrainer`, loss on the response only; hyperparameters in Table A3).

With the same tool prompt, the fine-tuned model reached 100% on validation (89.2% before training). There is no direct leakage: the training data contains no validation IDs and no identical validation statements. Problems within one skill differ mostly in the numbers, so the model has probably learned the code structure for each problem type, while Python does the arithmetic. On the public leaderboard the score is 0.99625; 4 test problems produced no answer, and 0 was submitted for them. Adapter: [huggingface.co/Onlychard/gemma-3-4b-kmit-math5-lora](https://huggingface.co/Onlychard/gemma-3-4b-kmit-math5-lora). The final submissions are listed in Table A2.

## How to reproduce

1. Put `train.csv`, `test.csv` and `sample_submission.csv` into `MyDrive/hw4/data/`, add `HF_TOKEN` to Colab secrets and accept the license of `google/gemma-3-4b-it`.
2. Open `hw4_math_llm_notebook.ipynb` in Colab with a T4 (the logic is in `hw4_math_llm.py`). The `RUN_*` toggles in the first cell switch stages on; disabled stages load saved results.
3. Download the adapter from Hugging Face (`huggingface-cli download Onlychard/gemma-3-4b-kmit-math5-lora --local-dir /content/drive/MyDrive/hw4/adapters/gemma_sft_v1/final`) or reproduce it with `RUN_TEACHER = True` and `RUN_SFT = True`.
4. Final submission: `SUB_MODEL = "gemma_sft_v1"`, `SUB_STRATEGY = "tool"`, `RUN_SUBMISSION = True`. Generation for 3561 problems took 1 h 13 min on a T4.

## Appendix

**Table A1.** All validation runs (306 problems).

| Run | acc | acc_model_fmt | no answer | chars per output |
|---|---|---|---|---|
| gemma_sft_v1, tool | 1.000 | 0.912 | 0.000 | – |
| gemma, tool | 0.892 | 0.814 | 0.010 | 339 |
| gemma, CoT | 0.869 | 0.856 | 0.000 | 231 |
| mamay, CoT | 0.846 | 0.833 | 0.000 | 211 |
| mamay, tool | 0.797 | 0.761 | 0.010 | 399 |
| mamay, zero-shot | 0.693 | 0.680 | 0.000 | 13 |
| gemma, zero-shot | 0.663 | 0.650 | 0.000 | 14 |

**Table A2.** Kaggle submissions, both selected as final.

| File | Model | Public |
|---|---|---|
| `gemma_sft_v1__tool.csv` | Gemma + LoRA, tool | 0.99625 |
| `mamay__cot.csv` | MamayLM, CoT | 0.86423 |

**Table A3.** LoRA fine-tuning setup.

| Parameter | Value |
|---|---|
| Base model | `google/gemma-3-4b-it`, 4-bit (QLoRA) |
| LoRA r / alpha / dropout | 16 / 16 / 0 |
| Learning rate | 2e-4, linear decay, 10 warmup steps |
| Epochs / optimizer steps | 2 / 278 |
| Effective batch | 16 (2 × 8 gradient accumulation) |
| Trainable parameters | 29.8M (0.69%) |
| Training data | 2218 verified Qwen3-4B solutions for 1215 fit problems |

**Fig. A1.**  Per-skill validation accuracy

![Fig. A1. Per-skill validation accuracy](images/per_skill_val.png)
