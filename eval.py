"""Evaluate one arm on the unseen GSM8K test problems (greedy, max 512 new tokens).

--decoding neutral (default): no repetition penalty, as in the main test.
--decoding default: the penalty of 1.1 that ships with Qwen2.5, as in the first test.
"""
import argparse, os, random, re
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTERS = "MariaGul28/gsm8k-rlvr-adapters"
ARMS = {"base": None, "sft": "lora_rollout", "sft_grpo": "lora_grpo",
        "pure_grpo": "lora_pure_grpo", "trl_grpo": "lora_trl_grpo"}
INSTR = "\nThink step by step inside <think></think>, then give only the final number inside <answer></answer>."
PATTERN = re.compile(r"<think>.*?</think>\s*<answer>(.*?)</answer>", re.DOTALL)

def last_number(s):
    s = re.sub(r"\b(\d{1,2}):([0-5]\d)(?!\d)",          # "2:00 PM" is 2, not 0
               lambda m: str(int(m[1]) + int(m[2]) / 60), s.replace(",", ""))
    n = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(n[-1]) if n else None

def items(data):
    out = []
    for ex in data:
        gold = ex["answer"].split("####")[1].strip().replace(",", "")
        if re.fullmatch(r"-?\d+", gold):
            out.append((ex["question"] + INSTR, float(gold)))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--adapters", default=DEFAULT_ADAPTERS, help="Hugging Face repo id or local folder")
    ap.add_argument("--decoding", choices=["neutral", "default"], default="neutral")
    a = ap.parse_args()
    extra = {"repetition_penalty": 1.0} if a.decoding == "neutral" else {}

    gsm = load_dataset("openai/gsm8k", "main")
    random.seed(0)                       # shuffle order matters: train first, then test
    pool = items(gsm["train"]); random.shuffle(pool)
    test = items(gsm["test"]); random.shuffle(test)
    test = test[100:100 + a.n]

    tok = AutoTokenizer.from_pretrained(NAME, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16, device_map="cuda")
    sub = ARMS[a.arm]
    if sub:
        if os.path.isdir(a.adapters):
            model = PeftModel.from_pretrained(model, os.path.join(a.adapters, sub))
        else:
            model = PeftModel.from_pretrained(model, a.adapters, subfolder=sub)
    model.eval(); model.config.use_cache = True

    strict = lenient = fmt = tokens = 0
    for i in range(0, len(test), 20):
        batch = test[i:i + 20]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p, _ in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=512, do_sample=False, **extra)
        for (_, gold), g in zip(batch, gen[:, enc.input_ids.shape[1]:]):
            text = tok.decode(g, skip_special_tokens=True)
            m = PATTERN.search(text)
            right = last_number(m.group(1) if m else text) == gold
            fmt += bool(m); lenient += right; strict += bool(m) and right
            tokens += int(((g != tok.pad_token_id) & (g != tok.eos_token_id)).sum())
    n = len(test)
    print(f"{a.arm}: n={n} strict {100*strict/n:.1f}% lenient {100*lenient/n:.1f}% "
          f"format {100*fmt/n:.1f}% tokens {tokens/n:.1f}")

if __name__ == "__main__":
    main()
