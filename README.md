# AIXXX GenAI project: Track A (Does RL really incentivize reasoning beyond the base model?)

Folder map (names follow the handout; content follows the rubric):
- phase1_transformers/         Phase 1: encoder / decoder / enc-dec from scratch
- phase3_peft_adaptation/      Phase 2 work: data, LoRA adapters, base vs adapted evaluation
- phase2_reasoning_synthesis/  Phase 3 work: reproduction, pass@k / dSE / entropy, pure-GRPO extension, errors

Setup: Qwen2.5-1.5B-Instruct, fp16 LoRA r=16 alpha=32 dropout=0.05, 7 projection modules, 18,464,768 trainable params.
Seeds: split seed 0; sampling seed 10000+problem_index. pass@k: T=0.6, top_p=0.95, max_new 512, N=64.
lora_grpo and lora_pure_grpo use a custom GRPO-style loop (group-normalised REINFORCE, no KL, no clipping):
200 steps, 4 prompts x 4 samples, lr 1e-5, T=1.0.
The work ran across several sessions; adapters and outputs were restored from backups.

## SFT->GRPO vs pure GRPO (hard-50)

    HYPOTHESIS TEST (hard-50, N=64 samples per problem, T=0.6). Percent; brackets = 95% bootstrap CI over problems.
    arm                          pass@1                pass@64                dSE(64)  solved@64
    base            47.5 [ 38.2,  56.5]    94.0 [ 86.0, 100.0]    46.5 [ 37.4,  55.8]  47/50
    sft_rollout     44.1 [ 35.2,  53.2]    88.0 [ 78.0,  96.0]    49.9 [ 40.7,  59.2]  44/50
    sft_grpo        53.0 [ 43.3,  63.0]    90.0 [ 82.0,  98.0]    41.0 [ 31.5,  50.5]  45/50
    pure_grpo       54.9 [ 44.4,  65.2]    96.0 [ 90.0, 100.0]    39.1 [ 29.3,  49.1]  48/50
    (dSE(64) = base pass@64 - model pass@1; smaller = the tuned model's single try is closer to base's best-of-64)
    
    Paired differences, pure_grpo minus sft_grpo (percentage points):
      pass@1   +1.9 [ -1.3,  +5.1]
      pass@4   +0.2 [ -4.0,  +3.9]
      pass@16  +2.3 [ -2.1,  +7.5]
      pass@64  +6.0 [ +0.0, +14.0]
      dSE(64)  -1.9 [ -5.1,  +1.3]   (negative = pure GRPO has the smaller gap)
    
    Coverage vs base (problems solved at least once in 64 tries):
      sft_rollout  lost [3, 18, 31]  gained []
      sft_grpo     lost [3, 31]  gained []
      pure_grpo    lost []  gained [47]
    
    Mean token entropy on the model's own samples (nats; lower = more peaked / less diverse):
      base         0.387 +/- 0.024 (SE)   change vs base +0%
      sft_rollout  0.341 +/- 0.028 (SE)   change vs base -12%
      sft_grpo     0.240 +/- 0.017 (SE)   change vs base -38%
      pure_grpo    0.346 +/- 0.026 (SE)   change vs base -10%
    
    DECISION RULE: the hypothesis is SUPPORTED if SFT->GRPO has a smaller dSE(64) than pure GRPO AND a pass@64 at least as high.
      SFT->GRPO: dSE 41.0, pass@64 90.0   |   pure GRPO: dSE 39.1, pass@64 96.0
      VERDICT: NOT SUPPORTED on this data (50 problems, one seed; read the CIs above before claiming more).

## How to run
The scripts are exported from one Kaggle notebook and keep its /kaggle/working paths.
Cell markers (# %%) give the notebook order. Notebook shell commands are left as comments.
- phase1_transformers/phase1.py: run top to bottom (requirements.txt in that folder).
- phase3_peft_adaptation/phase2_peft.py and phase2_reasoning_synthesis/phase3_track_a.py:
  run cell by cell on a T4 GPU. They were built over several sessions and reuse saved adapters and outputs.

## Error analysis
error_analysis_labelled.csv holds 88 hand-labelled failures, at most 25 per model
(SFT rollout had 29, so 4 are not labelled). Summary: error_labels_table.csv.

## Reproduce in one command (T4 GPU)
    pip install -r requirements.txt && python eval.py --arm trl_grpo

Arms: base, sft, sft_grpo, pure_grpo, trl_grpo. Adapter weights: https://huggingface.co/MariaGul28/gsm8k-rlvr-adapters
(the .safetensors files are not stored in the GitHub repo).

## 500 unseen GSM8K problems (greedy, max 512 new tokens)

| model | strict % | lenient % | format % | avg tokens |
|---|---|---|---|---|
| base | 55.8 | 60.8 | 89.2 | 182.7 |
| sft | 58.2 | 58.2 | 99.0 | 190.8 |
| sft_grpo | 65.6 | 65.6 | 99.0 | 201.4 |
| pure_grpo | 69.6 | 70.0 | 98.2 | 210.6 |
| trl_grpo | 61.2 | 61.2 | 99.4 | 205.1 |

Paired exact binomial tests (won/lost = problems the second model gets right/wrong relative to the first):

- sft vs base: strict won 77, lost 65, p = 0.36 | lenient won 63, lost 76, p = 0.31
- sft_grpo vs base: strict won 97, lost 48, p = 5.8e-05 | lenient won 75, lost 51, p = 0.04
- sft_grpo vs sft: strict won 89, lost 52, p = 0.0023 | lenient won 89, lost 52, p = 0.0023
- pure_grpo vs base: strict won 102, lost 33, p = 2.2e-09 | lenient won 83, lost 37, p = 3.2e-05
- pure_grpo vs sft_grpo: strict won 61, lost 41, p = 0.059 | lenient won 61, lost 39, p = 0.035
- trl_grpo vs base: strict won 83, lost 56, p = 0.027 | lenient won 64, lost 62, p = 0.93
- trl_grpo vs sft: strict won 58, lost 43, p = 0.16 | lenient won 58, lost 43, p = 0.16
- trl_grpo vs sft_grpo: strict won 39, lost 61, p = 0.035 | lenient won 39, lost 61, p = 0.035

![diagnostics](diagnostics.png)


## Official limit-of-RLVR harness (hard-50, N=64)

| model | pass@1 | pass@4 | pass@16 | pass@64 |
|---|---|---|---|---|
| base | 47.8 | 72.4 | 88.0 | 96.0 |
| sft_grpo | 53.8 | 75.9 | 88.6 | 94.0 |
| pure_grpo | 55.0 | 76.4 | 89.9 | 98.0 |

50 problems, one seed. Consistent with our own pipeline: SFT->GRPO does not beat pure GRPO, so the hypothesis is not supported.
