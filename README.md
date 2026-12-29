# AIXXX GenAI project: Track A (Does RL really incentivize reasoning beyond the base model?)

Folder map (names follow the handout; content follows the rubric):
- phase1_transformers/         Phase 1: encoder / decoder / enc-dec from scratch
- phase3_peft_adaptation/      Phase 2 work: data, LoRA adapters, base vs adapted evaluation
- phase2_reasoning_synthesis/  Phase 3 work: reproduction, pass@k / dSE / entropy, pure-GRPO extension, errors

Setup: Qwen2.5-1.5B-Instruct, fp16 LoRA r=16 alpha=32 dropout=0.05, 7 projection modules, 18,464,768 trainable params.
Seeds: split seed 0; sampling seed 10000+problem_index. pass@k: T=0.6, top_p=0.95, max_new 512, N=64.
lora_grpo and lora_pure_grpo use a custom GRPO-style loop (group-normalised REINFORCE, no KL, no clipping):
200 steps, 4 prompts x 4 samples, lr 1e-5, T=1.0. Their rollouts used the inherited penalty, top-k and top-p.
lora_trl_grpo uses trl.GRPOTrainer with the same budget and neutral sampling.
The work ran across several sessions; adapters and outputs were restored from backups.

## Main results

The main test uses neutral decoding: no repetition penalty and no top-k. Files: `phase2_reasoning_synthesis/main_evaluation/`.
Paper: `report/GRPO_Term_Paper_IEEE.pdf`.

- Every trained model beats the base model in the required format. All three GRPO models also beat it when format is ignored.
- SFT mainly teaches the format: its lenient gain is not significant.
- GRPO after SFT adds 2.4 points (custom loop) and 3.0 points (TRL). Neither is significant.
- Hypothesis (SFT->GRPO gives a smaller dSE and a pass@64 at least as high as pure GRPO): **not supported**.
- One training seed per model, so small differences are not a ranking.

### 500 unseen GSM8K problems (greedy, max 512 new tokens)

| model | strict % | lenient % | format % | avg tokens | correct per 1k tokens | strict %, first test |
|---|---|---|---|---|---|---|
| base | 58.2 | 64.4 | 88.4 | 167.8 | 3.47 | 55.8 |
| sft | 68.2 | 68.2 | 99.0 | 174.9 | 3.90 | 58.2 |
| sft_grpo | 70.6 | 70.6 | 99.0 | 185.4 | 3.81 | 65.6 |
| pure_grpo | 70.8 | 71.8 | 97.8 | 191.9 | 3.69 | 69.6 |
| trl_grpo | 71.2 | 71.2 | 98.4 | 192.5 | 3.70 | 61.2 |

Paired exact binomial tests (won/lost = problems the first model gets right/wrong relative to the second):

- sft vs base: strict won 96, lost 46, p = 3.3e-05 | lenient won 76, lost 57, p = 0.12
- sft_grpo vs base: strict won 99, lost 37, p = 1e-07 | lenient won 75, lost 44, p = 0.0057
- pure_grpo vs base: strict won 98, lost 35, p = 4.3e-08 | lenient won 77, lost 40, p = 0.0008
- trl_grpo vs base: strict won 99, lost 34, p = 1.5e-08 | lenient won 73, lost 39, p = 0.0017
- sft_grpo vs sft: strict won 59, lost 47, p = 0.29 | lenient won 59, lost 47, p = 0.29
- trl_grpo vs sft: strict won 48, lost 33, p = 0.12 | lenient won 48, lost 33, p = 0.12
- pure_grpo vs sft_grpo: strict won 47, lost 46, p = 1 | lenient won 48, lost 42, p = 0.6
- trl_grpo vs sft_grpo: strict won 45, lost 42, p = 0.83 | lenient won 45, lost 42, p = 0.83

### Hard-50 (64 samples per problem, T=0.6, top_p=0.95)

Percent, with 95% bootstrap intervals over problems.

| model | pass@1 | pass@4 | pass@16 | pass@64 | dSE(64) | solved |
|---|---|---|---|---|---|---|
| base | 53.9 [44.0, 63.9] | 76.0 [66.9, 84.6] | 90.9 [85.0, 95.9] | 98.0 [94.0, 100.0] | 44.1 | 49/50 |
| sft | 56.7 [46.8, 66.2] | 78.6 [69.6, 86.9] | 89.9 [82.6, 96.2] | 96.0 [90.0, 100.0] | 41.3 | 48/50 |
| sft_grpo | 59.7 [49.3, 69.8] | 78.4 [68.9, 87.0] | 88.2 [79.4, 95.7] | 92.0 [84.0, 98.0] | 38.3 | 46/50 |
| pure_grpo | 61.2 [51.2, 71.1] | 81.1 [72.4, 88.7] | 91.5 [83.8, 97.6] | 94.0 [86.0, 100.0] | 36.8 | 47/50 |
| trl_grpo | 60.1 [49.5, 70.4] | 77.8 [68.2, 86.6] | 89.5 [82.1, 95.8] | 96.0 [90.0, 100.0] | 37.9 | 48/50 |

| gain over base | k = 1 | k = 16 | k = 64 |
|---|---|---|---|
| sft | +2.8 [-1.6, 7.6] | -1.0 [-6.7, 4.4] | -2.0 [-10.0, 4.0] |
| sft_grpo | +5.8 [0.8, 11.2] | -2.7 [-8.1, 2.0] | -6.0 [-14.0, 2.0] |
| pure_grpo | +7.3 [3.5, 11.5] | +0.5 [-4.3, 4.9] | -4.0 [-12.0, 4.0] |
| trl_grpo | +6.2 [2.0, 11.0] | -1.4 [-6.0, 2.9] | -2.0 [-8.0, 4.0] |

SFT->GRPO minus pure GRPO: pass@1 -1.5 [-4.8, 2.0], pass@64 -2.0 [-10.0, 4.0].

### Token entropy (hard-50, 4 samples per problem, T=1)

| model | entropy (nats) | change vs base |
|---|---|---|
| base | 0.422 | - |
| sft | 0.265 | -37% |
| sft_grpo | 0.202 | -52% |
| pure_grpo | 0.394 | -7% |
| trl_grpo | 0.219 | -48% |

![diagnostics](diagnostics.png)

## Why there are two tests

Qwen2.5 ships with default generation settings (repetition penalty 1.1, top-k 20, top-p 0.8), and `transformers` applies any
that are not set. The first test inherited the penalty in every run. The main test repeats everything with the penalty and
top-k switched off, and reads clock times correctly ("2:00 PM" is 2, not 0). The adapters are the same; nothing was retrained.

The first test made SFT->GRPO look 7.4 points better than SFT (p = 0.0023), because the two custom GRPO models had trained with
the penalty on. Without it the difference is 2.4 points. The first-test files are kept for comparison, and the 88 error labels
come from them:
- `phase3_peft_adaptation/*_results.json`, and all of `phase2_reasoning_synthesis/` outside `main_evaluation/`
- numbers: `results_500.md`, `phase2_reasoning_synthesis/hypothesis_test.txt`

## How to run
The scripts are exported from one Kaggle notebook and keep its /kaggle/working paths.
Cell markers (# %%) give the notebook order. Notebook shell commands are left as comments.
- phase1_transformers/phase1.py: run top to bottom (requirements.txt in that folder).
- phase3_peft_adaptation/phase2_peft.py and phase2_reasoning_synthesis/phase3_track_a.py:
  run cell by cell on a T4 GPU. They were built over several sessions and reuse saved adapters and outputs.

## Error analysis
error_analysis_labelled.csv holds 88 hand-labelled failures, at most 25 per model
(SFT rollout had 29, so 4 are not labelled). Summary: error_labels_table.csv.
They come from the first test (penalty on).

## Reproduce in one command (T4 GPU)
    pip install -r requirements.txt && python eval.py --arm trl_grpo

Arms: base, sft, sft_grpo, pure_grpo, trl_grpo. Adapter weights: https://huggingface.co/MariaGul28/gsm8k-rlvr-adapters
(the .safetensors files are not stored in the GitHub repo).
This gives the main test. Add `--decoding default` to repeat the first test. The other numbers can be recomputed from the saved
answers, without a GPU: `python phase2_reasoning_synthesis/main_evaluation/recompute.py`

## Official limit-of-RLVR harness (hard-50, N=64, first-test settings)

| model | pass@1 | pass@4 | pass@16 | pass@64 |
|---|---|---|---|---|
| base | 47.8 | 72.4 | 88.0 | 96.0 |
| sft_grpo | 53.8 | 75.9 | 88.6 | 94.0 |
| pure_grpo | 55.0 | 76.4 | 89.9 | 98.0 |

Printed grading. With the "2:00 PM" and 100x-tolerance errors corrected, pass@64 is 96 / 96 / 100.
50 problems, one seed. Consistent with our own pipeline: SFT->GRPO does not beat pure GRPO, so the hypothesis is not supported.
