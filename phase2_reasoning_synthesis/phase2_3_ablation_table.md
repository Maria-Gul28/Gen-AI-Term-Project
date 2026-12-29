# Phase 2.3: base vs PEFT, 500 unseen problems
Main test: greedy, no repetition penalty, max 512 new tokens.

| Model | Format | Strict acc | Lenient acc | Avg tokens |
|---|---|---|---|---|
| base | 88.4% | 58.2% | 64.4% | 167.8 |
| sft | 99.0% | 68.2% | 68.2% | 174.9 |
| sft_grpo | 99.0% | 70.6% | 70.6% | 185.4 |

Paired tests: see results_500.md. SFT gains 10.0 points strict (p = 3.3e-05) and 3.8 lenient (p = 0.12).

## First test, with the inherited repetition penalty (copied from notebook outputs)
Greedy decoding, max 512 new tokens. Strict = right answer AND <think>/<answer> format.

| Test set | Model | Format | Strict acc | Lenient acc | Avg tokens |
|---|---|---|---|---|---|
| 100 problems | base | 92.0% | 55.0% | 59.0% | 179.3 |
| 100 problems | rollout-SFT | 98.0% | 59.0% | 59.0% | 200.2 |
| 100 problems | SFT->GRPO | 98.0% | 62.0% | 62.0% | 207.7 |
| 500 unseen | base | 89.2% | 55.8% | 60.8% | 182.7 |
| 500 unseen | rollout-SFT | 99.0% | 58.2% | 58.2% | 190.8 |
| 500 unseen | SFT->GRPO | 99.0% | 65.6% | 65.6% | 201.4 |

Paired sign tests vs base on the 500 set (strict): SFT lost 65 / won 77, p=0.356; GRPO lost 48 / won 97, p=5.8e-05.
Lenient: SFT lost 76 / won 63, p=0.309; GRPO lost 51 / won 75, p=0.040.
First SFT run on gold GSM8K traces (100 test, 350-token cap): format 100%, strict 44% vs base 50%, tokens 100 vs 182.
