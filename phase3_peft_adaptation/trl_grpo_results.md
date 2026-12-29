# SFT then GRPO with trl.GRPOTrainer (500 unseen GSM8K problems, greedy)

## Main test: no repetition penalty

| Model | Format | Strict acc | Lenient acc | Avg tokens |
|---|---|---|---|---|
| base | 88.4% | 58.2% | 64.4% | 167.8 |
| sft | 99.0% | 68.2% | 68.2% | 174.9 |
| sft_grpo | 99.0% | 70.6% | 70.6% | 185.4 |
| trl_grpo | 98.4% | 71.2% | 71.2% | 192.5 |

- trl_grpo vs base: strict won 99, lost 34, p = 1.5e-08 | lenient won 73, lost 39, p = 0.0017
- trl_grpo vs sft: strict won 48, lost 33, p = 0.12 | lenient won 48, lost 33, p = 0.12
- trl_grpo vs sft_grpo: strict won 45, lost 42, p = 0.83 | lenient won 45, lost 42, p = 0.83

## First test, with the inherited repetition penalty

| model | strict % | lenient % | format % | avg tokens |
|---|---|---|---|---|
| base | 55.8 | 60.8 | 89.2 | 182.7 |
| sft | 58.2 | 58.2 | 99.0 | 190.8 |
| sft_grpo_custom | 65.6 | 65.6 | 99.0 | 201.4 |
| sft_grpo_trl | 61.2 | 61.2 | 99.4 | 205.1 |

trl vs base (strict): won 83, lost 56, exact p = 0.0271
trl vs sft (strict): won 58, lost 43, exact p = 0.163
trl vs sft_grpo_custom (strict): won 39, lost 61, exact p = 0.0352
