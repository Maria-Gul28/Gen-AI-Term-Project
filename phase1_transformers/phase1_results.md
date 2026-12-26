# Phase 1 results (copied from the notebook's printed outputs)
- Encoder-only classifier: 100% test accuracy; padding-mask invariance test: True.
- Decoder-only LM: causal-mask test: True; held-out exact matches 11/16.
- Encoder-decoder: final answer correct 16/16 (original split); fair split (unseen operand pairs) final answer 13/19, exact match 6/19.
- All three use MAX_SEQ_LEN = 128, d_model 128, hand-written multi-head attention, positional encoding, FFN, residual + LayerNorm, causal/padding masks.

## Rerun of the exported phase1.py (2026-12-21)
Encoder-decoder, fair split: final answer 7/19, exact match 5/19 (reported run above: 13/19 and 6/19). Scores on this small test vary between runs.
