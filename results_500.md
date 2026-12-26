## 500 unseen GSM8K problems (greedy)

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
