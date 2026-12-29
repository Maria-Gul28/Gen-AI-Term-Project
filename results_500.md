## 500 unseen GSM8K problems (greedy)

### Main test: no repetition penalty

| model | strict % | lenient % | format % | avg tokens | correct per 1k tokens | strict %, first test |
|---|---|---|---|---|---|---|
| base | 58.2 | 64.4 | 88.4 | 167.8 | 3.47 | 55.8 |
| sft | 68.2 | 68.2 | 99.0 | 174.9 | 3.90 | 58.2 |
| sft_grpo | 70.6 | 70.6 | 99.0 | 185.4 | 3.81 | 65.6 |
| pure_grpo | 70.8 | 71.8 | 97.8 | 191.9 | 3.69 | 69.6 |
| trl_grpo | 71.2 | 71.2 | 98.4 | 192.5 | 3.70 | 61.2 |

Paired exact binomial tests:
- sft vs base: strict won 96, lost 46, p = 3.3e-05 | lenient won 76, lost 57, p = 0.12
- sft_grpo vs base: strict won 99, lost 37, p = 1e-07 | lenient won 75, lost 44, p = 0.0057
- pure_grpo vs base: strict won 98, lost 35, p = 4.3e-08 | lenient won 77, lost 40, p = 0.0008
- trl_grpo vs base: strict won 99, lost 34, p = 1.5e-08 | lenient won 73, lost 39, p = 0.0017
- sft_grpo vs sft: strict won 59, lost 47, p = 0.29 | lenient won 59, lost 47, p = 0.29
- trl_grpo vs sft: strict won 48, lost 33, p = 0.12 | lenient won 48, lost 33, p = 0.12
- pure_grpo vs sft_grpo: strict won 47, lost 46, p = 1 | lenient won 48, lost 42, p = 0.6
- trl_grpo vs sft_grpo: strict won 45, lost 42, p = 0.83 | lenient won 45, lost 42, p = 0.83

### First test: inherited repetition penalty 1.1 (kept for comparison)

| model | strict % | lenient % | format % | avg tokens |
|---|---|---|---|---|
| base | 55.8 | 60.8 | 89.2 | 182.7 |
| sft | 58.2 | 58.2 | 99.0 | 190.8 |
| sft_grpo | 65.6 | 65.6 | 99.0 | 201.4 |
| pure_grpo | 69.6 | 70.0 | 98.2 | 210.6 |
| trl_grpo | 61.2 | 61.2 | 99.4 | 205.1 |

Paired exact binomial tests:
- sft vs base: strict won 77, lost 65, p = 0.36 | lenient won 63, lost 76, p = 0.31
- sft_grpo vs base: strict won 97, lost 48, p = 5.8e-05 | lenient won 75, lost 51, p = 0.04
- sft_grpo vs sft: strict won 89, lost 52, p = 0.0023 | lenient won 89, lost 52, p = 0.0023
- pure_grpo vs base: strict won 102, lost 33, p = 2.2e-09 | lenient won 83, lost 37, p = 3.2e-05
- pure_grpo vs sft_grpo: strict won 61, lost 41, p = 0.059 | lenient won 61, lost 39, p = 0.035
- trl_grpo vs base: strict won 83, lost 56, p = 0.027 | lenient won 64, lost 62, p = 0.93
- trl_grpo vs sft: strict won 58, lost 43, p = 0.16 | lenient won 58, lost 43, p = 0.16
- trl_grpo vs sft_grpo: strict won 39, lost 61, p = 0.035 | lenient won 39, lost 61, p = 0.035
