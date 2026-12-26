# SFT then GRPO with trl.GRPOTrainer (500 unseen GSM8K problems, greedy)

| model | strict % | lenient % | format % | avg tokens |
|---|---|---|---|---|
| base | 55.8 | 60.8 | 89.2 | 182.7 |
| sft | 58.2 | 58.2 | 99.0 | 190.8 |
| sft_grpo_custom | 65.6 | 65.6 | 99.0 | 201.4 |
| sft_grpo_trl | 61.2 | 61.2 | 99.4 | 205.1 |

trl vs base (strict): won 83, lost 56, exact p = 0.0271
trl vs sft (strict): won 58, lost 43, exact p = 0.163
trl vs sft_grpo_custom (strict): won 39, lost 61, exact p = 0.0352
