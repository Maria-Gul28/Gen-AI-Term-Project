# %% notebook cell 16
from datasets import load_dataset
import re, random, json
random.seed(0)

gsm = load_dataset("openai/gsm8k", "main")

INSTR = "\nThink step by step inside <think></think>, then give only the final number inside <answer></answer>."

def convert(ex):
    steps, final = ex["answer"].split("####")
    steps = re.sub(r"<<.*?>>", "", steps).strip()        # remove the calculator annotations
    final = final.strip().replace(",", "")
    return {"prompt": ex["question"] + INSTR,
            "completion": f"<think>\n{steps}\n</think>\n<answer>{final}</answer>",
            "question": ex["question"], "gold": final}

# Curation: keep short, clean examples (<= 6 reasoning lines, whole-number answers)
pool = [convert(e) for e in gsm["train"]]
pool = [e for e in pool if e["completion"].count("\n") <= 8 and re.fullmatch(r"-?\d+", e["gold"])]
random.shuffle(pool)
train = pool[:500]

test = [convert(e) for e in gsm["test"]]
test = [e for e in test if re.fullmatch(r"-?\d+", e["gold"])]
random.shuffle(test)
test = test[:100]

json.dump(train, open("train.json", "w")); json.dump(test, open("test.json", "w"))
print(len(train), "train,", len(test), "test")
print(train[0]["prompt"]); print(train[0]["completion"])

# %% notebook cell 18
pass  # notebook command: !pip uninstall -y -q torchao   # do not upgrade other packages: it broke huggingface_hub

# %% notebook cell 19
import json, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

train = json.load(open("train.json")); test = json.load(open("test.json"))
name = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="cuda")

def last_number(s):
    nums = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(nums[-1]) if nums else None

def evaluate(model, data, bs=20, max_new=350):
    model.eval()
    rows = []
    for i in range(0, len(data), bs):
        batch = data[i:i + bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": e["prompt"]}],
                 tokenize=False, add_generation_prompt=True) for e in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        for e, g in zip(batch, out[:, enc.input_ids.shape[1]:]):
            text = tok.decode(g, skip_special_tokens=True)
            n_tok = int((g != tok.pad_token_id).sum())
            m = re.search(r"<think>.*?</think>\s*<answer>(.*?)</answer>", text, re.DOTALL)
            fmt_ok = m is not None
            gold = float(e["gold"])
            strict = fmt_ok and last_number(m.group(1)) == gold        # right answer AND right format
            lenient = last_number(m.group(1) if fmt_ok else text) == gold  # right answer, any format
            rows.append(dict(q=e["question"], gold=e["gold"], text=text, tokens=n_tok,
                             fmt=fmt_ok, strict=strict, lenient=lenient))
    n = len(rows)
    print(f"format compliance : {sum(r['fmt'] for r in rows)/n:.1%}")
    print(f"accuracy (strict) : {sum(r['strict'] for r in rows)/n:.1%}")
    print(f"accuracy (lenient): {sum(r['lenient'] for r in rows)/n:.1%}")
    print(f"avg output tokens : {sum(r['tokens'] for r in rows)/n:.0f}")
    return rows

base_rows = evaluate(model, test)
json.dump(base_rows, open("base_results.json", "w"))
print(base_rows[0]["text"])

# %% notebook cell 20
import random, matplotlib.pyplot as plt
from peft import LoraConfig, get_peft_model
random.seed(0); torch.manual_seed(0)

# --- LoRA setup ---
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, cfg)
model.print_trainable_parameters()          # <- report this in your paper
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.config.use_cache = False

# --- Build training examples (loss only on the completion) ---
def build(e):
    p = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}], tokenize=False, add_generation_prompt=True)
    p_ids = tok(p, add_special_tokens=False).input_ids
    c_ids = tok(e["completion"] + "<|im_end|>", add_special_tokens=False).input_ids
    return p_ids + c_ids, [-100] * len(p_ids) + c_ids

data = [build(e) for e in train]

def batchify(items):
    n = max(len(x) for x, _ in items)
    ids = torch.full((len(items), n), tok.pad_token_id); lab = torch.full((len(items), n), -100); att = torch.zeros(len(items), n, dtype=torch.long)
    for i, (x, y) in enumerate(items):
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
    return ids.cuda(), lab.cuda(), att.cuda()

# --- Training loop ---
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda")
EPOCHS, BS, ACC = 2, 4, 4                      # effective batch size = 16
steps_total = EPOCHS * (len(data) // (BS * ACC))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 5) * max(0.0, 1 - s / steps_total))
losses, step = [], 0
model.train()
for ep in range(EPOCHS):
    random.shuffle(data)
    for i in range(0, len(data) - BS * ACC + 1, BS * ACC):
        tot = 0.0
        for j in range(ACC):
            ids, lab, att = batchify(data[i + j * BS: i + (j + 1) * BS])
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / ACC
            scaler.scale(loss).backward(); tot += loss.item()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
        losses.append(tot); step += 1
        if step % 5 == 0: print(f"step {step}/{steps_total}  loss {tot:.3f}")

plt.plot(losses); plt.xlabel("optimizer step"); plt.ylabel("loss"); plt.title("LoRA SFT loss"); plt.show()
model.save_pretrained("lora_sft")

# --- "After" evaluation ---
model.config.use_cache = True
sft_rows = evaluate(model, test)
json.dump(sft_rows, open("sft_results.json", "w"))

# %% notebook cell 21
import shutil
from IPython.display import FileLink, display

shutil.make_archive("/kaggle/working/phase2_files", "zip", ".", "lora_sft")
for f in ["phase2_files.zip", "base_results.json", "sft_results.json", "train.json", "test.json"]:
    display(FileLink(f))   # also listed in the Output panel on the right

# %% notebook cell 22
import json
from scipy.stats import binomtest
b, s = (json.load(open(f)) for f in ("base_results.json", "sft_results.json"))
lost = sum(x["strict"] and not y["strict"] for x, y in zip(b, s))
won  = sum(y["strict"] and not x["strict"] for x, y in zip(b, s))
print(lost, won, binomtest(lost, lost + won, 0.5).pvalue)
print("hit token cap:", sum(x["tokens"] >= 350 for x in b), sum(y["tokens"] >= 350 for y in s))

# %% notebook cell 24
import json, re, random, os, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
OUT = "/kaggle/working/lrm"; os.makedirs(OUT, exist_ok=True)

INSTR = "\nThink step by step inside <think></think>, then give only the final number inside <answer></answer>."
gsm = load_dataset("openai/gsm8k", "main")

def items(split):
    out = []
    for ex in gsm[split]:
        gold = ex["answer"].split("####")[1].strip().replace(",", "")
        if re.fullmatch(r"-?\d+", gold):
            out.append(dict(question=ex["question"], prompt=ex["question"] + INSTR, gold=gold))
    return out

random.seed(0)
pool = items("train"); random.shuffle(pool)
test = items("test");  random.shuffle(test); test = test[:100]

name = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
model.eval()

def last_number(s):
    n = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(n[-1]) if n else None

PATTERN = re.compile(r"<think>.*?</think>\s*<answer>(.*?)</answer>", re.DOTALL)

def generate(batch, max_new=512, **kw):
    texts = [tok.apply_chat_template([{"role": "user", "content": e["prompt"]}],
             tokenize=False, add_generation_prompt=True) for e in batch]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, **kw)
    return out[:, enc.input_ids.shape[1]:]

# %% notebook cell 26
TARGET, BS, K = 500, 8, 4
path = f"{OUT}/train_rollout.json"
state = json.load(open(path)) if os.path.exists(path) else {"next": 0, "data": []}

while len(state["data"]) < TARGET and state["next"] < len(pool):
    start = state["next"]
    batch = pool[start:start + BS]
    torch.manual_seed(start)
    gen = generate(batch, do_sample=True, temperature=0.7, top_p=0.95, num_return_sequences=K)
    for i, e in enumerate(batch):
        good = []
        for g in gen[i * K:(i + 1) * K]:
            text = tok.decode(g, skip_special_tokens=True).strip()
            m = PATTERN.fullmatch(text)          # nothing before <think> or after </answer>
            if m and last_number(m.group(1)) == float(e["gold"]):
                good.append(text)
        if good:                                 # random pick: no length bias
            state["data"].append(dict(e, completion=random.choice(good)))
    state["next"] = start + len(batch)
    json.dump(state, open(path, "w"))
    print(f"kept {len(state['data'])} / tried {state['next']}")

train = state["data"][:TARGET]
lengths = [len(tok(e["completion"]).input_ids) for e in train]
print(len(train), "examples, avg completion tokens:", round(sum(lengths) / len(lengths)))
print(train[0]["completion"])

# %% notebook cell 28
def evaluate(label, bs=20):
    model.eval()
    rows = []
    for i in range(0, len(test), bs):
        batch = test[i:i + bs]
        for e, g in zip(batch, generate(batch, do_sample=False)):
            text = tok.decode(g, skip_special_tokens=True)
            m = PATTERN.search(text)
            right = last_number(m.group(1) if m else text) == float(e["gold"])
            rows.append(dict(q=e["question"], gold=e["gold"], text=text,
                             tokens=int((g != tok.pad_token_id).sum()),
                             fmt=bool(m), strict=bool(m) and right, lenient=right))
    for k in ("fmt", "strict", "lenient", "tokens"):
        v = sum(r[k] for r in rows) / len(rows)
        print(label, k, round(v, 3))
    json.dump(rows, open(f"{OUT}/{label}_results.json", "w"))
    return rows

base_rows = evaluate("base_512")

# %% notebook cell 29
# Rollout-SFT LoRA training. It ran in an earlier session and the adapter was restored from backup.
# RETRAIN stays False so the saved adapter, which the Phase 3 results depend on, is not overwritten.
RETRAIN = False

if not RETRAIN:
    from IPython.display import Image, display
    print("Training skipped: using the saved adapter in /kaggle/working/lrm/lora_rollout")
    display(Image("/kaggle/working/lrm/rollout_loss.png"))
else:
    import matplotlib.pyplot as plt
    from peft import LoraConfig, get_peft_model
    random.seed(0); torch.manual_seed(0)

    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False

    def build(e):
        p = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(p, add_special_tokens=False).input_ids
        c_ids = tok(e["completion"] + "<|im_end|>", add_special_tokens=False).input_ids
        return p_ids + c_ids, [-100] * len(p_ids) + c_ids

    data = [build(e) for e in train]

    def batchify(rows):
        n = max(len(x) for x, _ in rows)
        ids = torch.full((len(rows), n), tok.pad_token_id)
        lab = torch.full((len(rows), n), -100)
        att = torch.zeros(len(rows), n, dtype=torch.long)
        for i, (x, y) in enumerate(rows):
            ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
        return ids.cuda(), lab.cuda(), att.cuda()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    EPOCHS, BS, ACC = 2, 4, 4
    total = EPOCHS * (len(data) // (BS * ACC))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 5) * max(0.0, 1 - s / total))
    losses = []
    model.train()
    for ep in range(EPOCHS):
        random.shuffle(data)
        for i in range(0, len(data) - BS * ACC + 1, BS * ACC):
            tot = 0.0
            for j in range(ACC):
                ids, lab, att = batchify(data[i + j * BS: i + (j + 1) * BS])
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / ACC
                scaler.scale(loss).backward(); tot += loss.item()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
            losses.append(tot)
            if len(losses) % 5 == 0: print(f"step {len(losses)}/{total}  loss {tot:.3f}")

    plt.plot(losses); plt.xlabel("training step"); plt.ylabel("loss"); plt.title("Rollout-SFT LoRA loss")
    plt.savefig(f"{OUT}/rollout_loss.png", dpi=200); plt.show()
    model.save_pretrained(f"{OUT}/lora_rollout")

# %% notebook cell 31
from scipy.stats import binomtest
model.gradient_checkpointing_disable()
model.config.use_cache = True
new_rows = evaluate("rollout_sft")
for k in ("strict", "lenient"):
    lost = sum(a[k] and not b[k] for a, b in zip(base_rows, new_rows))
    won  = sum(b[k] and not a[k] for a, b in zip(base_rows, new_rows))
    p = binomtest(lost, lost + won, 0.5).pvalue if lost + won else 1.0
    print(f"{k}: lost {lost}, won {won}, p = {p:.3f}")

# %% notebook cell 33
import gc, torch

for v in ["model", "opt", "params", "p", "logits", "logp", "loss", "seq", "gen", "enc"]:
    globals().pop(v, None)
gc.collect()
torch.cuda.empty_cache()

model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
model.eval()

print("adapter attached:", hasattr(model, "peft_config"))           # should be False
print("GPU memory in use (GB):", round(torch.cuda.memory_allocated() / 1e9, 1))

# %% notebook cell 34
from peft import PeftModel

assert not hasattr(model, "peft_config"), "Restart the runtime and reload the base model first"

SFT, GRPO = f"{OUT}/lora_rollout", f"{OUT}/lora_grpo"
start = json.load(open(f"{GRPO}/step.json"))["step"] if os.path.exists(f"{GRPO}/step.json") else 0
model = PeftModel.from_pretrained(model, GRPO if start else SFT, is_trainable=True)
model.eval()
assert any(p.abs().sum() > 0 for n, p in model.named_parameters() if "lora_B" in n), "Adapter did not load"

params = [p for p in model.parameters() if p.requires_grad]
for p in params: p.data = p.data.float()
opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda")

STEPS, P, G = 200, 4, 4
train_pool = pool[1000:]

def reward(text, gold):
    m = PATTERN.search(text)
    right = last_number(m.group(1) if m else text) == float(gold)
    return 1.0 * right + 0.1 * bool(m)

for step in range(start, STEPS):
    torch.manual_seed(step)
    opt.zero_grad()
    rs, used = [], 0
    for e in train_pool[step * P:(step + 1) * P]:
        text = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}],
               tokenize=False, add_generation_prompt=True)
        enc = tok([text], return_tensors="pt").to("cuda")
        n = enc.input_ids.shape[1]
        model.config.use_cache = True
        with torch.no_grad():
            seq = model.generate(**enc, max_new_tokens=512, do_sample=True,
                                 temperature=1.0, num_return_sequences=G)
        gen = seq[:, n:]
        r = torch.tensor([reward(tok.decode(g, skip_special_tokens=True), e["gold"]) for g in gen], device="cuda")
        rs += r.tolist()
        if r.max() == r.min():
            continue
        used += 1
        adv = (r - r.mean()) / (r.std() + 1e-4)
        end = (gen == tok.eos_token_id) | (gen == tok.pad_token_id)
        cm = (end.cumsum(1) - end.int()) == 0

        model.config.use_cache = False
        for j in range(G):                      # one sample at a time
            L = int(cm[j].sum())
            ids = seq[j:j+1, :n + L]
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids).logits[:, n - 1:-1]
            logp = logits.float().log_softmax(-1).gather(-1, ids[:, n:].unsqueeze(-1)).squeeze(-1)
            loss = -adv[j] * logp.mean() / (G * P)
            scaler.scale(loss).backward()
            del logits, logp, loss

    if used:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()

    print(f"step {step+1}/{STEPS}  mean reward {sum(rs)/len(rs):.2f}  useful {used}/{P}")
    if (step + 1) % 25 == 0 or step + 1 == STEPS:
        model.save_pretrained(GRPO)
        json.dump({"step": step + 1}, open(f"{GRPO}/step.json", "w"))

# %% notebook cell 35
import json, numpy as np, matplotlib.pyplot as plt
rows = [[1, 0.66, 1], [2, 0.73, 3], [3, 0.6, 4], [4, 0.91, 3], [5, 0.72, 2], [6, 0.66, 4], [7, 0.73, 3], [8, 0.6, 0], [9, 0.85, 2], [10, 0.79, 1], [11, 0.73, 2], [12, 0.66, 4], [13, 1.1, 0], [14, 0.66, 3], [15, 0.48, 2], [16, 0.73, 2], [17, 0.66, 2], [18, 0.91, 3], [19, 0.71, 2], [20, 0.85, 3], [21, 0.71, 2], [22, 0.91, 1], [23, 0.73, 1], [24, 0.91, 2], [25, 0.78, 2], [26, 0.98, 2], [27, 0.73, 3], [28, 0.97, 1], [29, 0.91, 1], [30, 0.91, 3], [31, 0.66, 2], [32, 0.79, 1], [33, 0.66, 2], [34, 0.91, 2], [35, 0.98, 1], [36, 1.1, 0], [37, 0.73, 2], [38, 0.79, 1], [39, 0.59, 1], [40, 0.79, 2], [41, 0.91, 3], [42, 0.6, 2], [43, 0.98, 2], [44, 0.73, 1], [45, 0.85, 2], [46, 0.79, 3], [47, 1.04, 1], [48, 0.98, 1], [49, 0.98, 1], [50, 0.54, 2], [51, 0.98, 1], [52, 0.73, 3], [53, 0.79, 3], [54, 0.98, 1], [55, 1.1, 0], [56, 0.73, 2], [57, 0.79, 2], [58, 0.91, 2], [59, 0.98, 2], [60, 0.91, 2], [61, 0.91, 2], [62, 0.98, 2], [63, 0.6, 2], [64, 1.1, 0], [65, 1.1, 0], [66, 0.79, 2], [67, 0.54, 2], [68, 0.73, 3], [69, 0.79, 1], [70, 0.91, 3], [71, 0.84, 1], [72, 1.1, 0], [73, 0.91, 1], [74, 0.91, 1], [75, 0.91, 1], [76, 0.85, 0], [77, 0.98, 1], [78, 0.91, 3], [79, 0.98, 2], [80, 0.85, 0], [81, 0.79, 1], [82, 0.91, 1], [83, 0.66, 3], [84, 0.98, 2], [85, 0.85, 2], [86, 1.1, 0], [87, 0.91, 2], [88, 0.6, 4], [89, 0.79, 2], [90, 1.04, 1], [91, 0.98, 1], [92, 0.85, 2], [93, 1.04, 1], [94, 0.98, 2], [95, 1.04, 1], [96, 0.79, 1], [97, 0.79, 2], [98, 1.04, 1], [99, 0.91, 2], [100, 0.85, 0], [101, 1.04, 1], [102, 0.91, 2], [103, 0.73, 1], [104, 0.85, 2], [105, 0.98, 1], [106, 0.53, 2], [107, 1.04, 1], [108, 0.85, 2], [109, 0.98, 1], [110, 1.04, 1], [111, 0.6, 3], [112, 1.1, 0], [113, 0.65, 2], [114, 0.85, 3], [115, 0.66, 1], [116, 1.04, 1], [117, 1.1, 0], [118, 0.6, 2], [119, 1.1, 0], [120, 0.98, 1], [121, 0.85, 0], [122, 0.59, 3], [123, 0.85, 3], [124, 0.79, 2], [125, 0.48, 2], [126, 0.98, 1], [127, 1.04, 1], [128, 0.98, 1], [129, 0.85, 0], [130, 0.66, 2], [131, 0.98, 2], [132, 0.91, 2], [133, 0.77, 3], [134, 1.04, 1], [135, 0.91, 2], [136, 0.66, 1], [137, 0.91, 1], [138, 0.53, 3], [139, 1.1, 0], [140, 0.54, 2], [141, 0.91, 2], [142, 0.79, 1], [143, 1.04, 1], [144, 0.85, 0], [145, 0.35, 2], [146, 0.66, 2], [147, 0.91, 2], [148, 1.04, 1], [149, 0.73, 1], [150, 0.98, 1], [151, 1.1, 0], [152, 0.73, 3], [153, 1.1, 0], [154, 0.79, 3], [155, 0.79, 1], [156, 0.91, 2], [157, 0.66, 1], [158, 0.91, 2], [159, 0.98, 1], [160, 0.85, 0], [161, 0.54, 2], [162, 0.79, 2], [163, 0.91, 2], [164, 0.91, 2], [165, 0.6, 2], [166, 1.04, 1], [167, 0.91, 1], [168, 0.91, 1], [169, 0.98, 1], [170, 0.73, 1], [171, 1.04, 1], [172, 0.85, 2], [173, 0.79, 1], [174, 0.66, 1], [175, 0.91, 2], [176, 1.04, 1], [177, 0.79, 1], [178, 0.85, 2], [179, 0.98, 2], [180, 0.98, 1], [181, 0.79, 1], [182, 1.04, 1], [183, 0.91, 2], [184, 0.54, 2], [185, 0.73, 3], [186, 1.09, 1], [187, 0.54, 2], [188, 0.85, 0], [189, 0.98, 1], [190, 0.85, 0], [191, 1.04, 1], [192, 0.98, 2], [193, 0.91, 3], [194, 0.9, 1], [195, 0.91, 3], [196, 0.59, 1], [197, 1.04, 1], [198, 1.1, 0], [199, 0.6, 2], [200, 0.85, 0]]   # [step, mean reward, useful prompt groups out of 4]
S = [r[0] for r in rows]; R = np.array([r[1] for r in rows])
json.dump(rows, open("/kaggle/working/lrm/train_log_sft_grpo_from_output.json", "w"))
plt.plot(S, R, alpha=.3); plt.plot(S[19:], np.convolve(R, np.ones(20)/20, "valid"), lw=2)
plt.xlabel("GRPO step"); plt.ylabel("mean reward (max 1.1)"); plt.title("SFT->GRPO training reward")
plt.savefig("/kaggle/working/lrm/sft_grpo_reward.png", dpi=200); plt.show()

# %% notebook cell 37
model.set_adapter("default"); model.config.use_cache = True
grpo_rows = evaluate("sft_grpo")

# %% notebook cell 38
from scipy.stats import binomtest
hard_q = [r["q"] for r in grpo_rows]
by_q = lambda rows: {r["q"]: r for r in rows}
B, S, G = by_q(base_rows), by_q(new_rows), by_q(grpo_rows)

for name, D in [("base", B), ("sft_rollout", S), ("sft_grpo", G)]:
    rs = [D[q] for q in hard_q]
    print(name, "strict", sum(r["strict"] for r in rs)/50, "tokens", round(sum(r["tokens"] for r in rs)/50))

for name, D in [("sft_rollout", S), ("sft_grpo", G)]:
    lost = sum(B[q]["strict"] and not D[q]["strict"] for q in hard_q)
    won  = sum(D[q]["strict"] and not B[q]["strict"] for q in hard_q)
    print(name, "vs base: lost", lost, "won", won, binomtest(lost, lost+won, 0.5).pvalue if lost+won else 1.0)

# %% notebook cell 39
lost = sum(S[q]["strict"] and not G[q]["strict"] for q in hard_q)
won  = sum(G[q]["strict"] and not S[q]["strict"] for q in hard_q)
print("grpo vs sft_rollout: lost", lost, "won", won, binomtest(lost, lost+won, 0.5).pvalue)

# %% notebook cell 40
random.seed(0)
pool_chk = items("train"); random.shuffle(pool_chk)   # keeps the random sequence identical
t = items("test"); random.shuffle(t)
test_all = t[:100]
assert {e["question"] for e in test_all} == {r["q"] for r in base_rows}, "not the original 100"

hard = [test_all[i] for i in sorted(range(100), key=lambda i: -steps[test_all[i]["question"]])[:50]]

# %% notebook cell 41
test = test_all
model.set_adapter("default"); model.config.use_cache = True
grpo100 = evaluate("sft_grpo_100")
test = hard

# %% notebook cell 42
import json, shutil
json.dump(test_all, open(f"{OUT}/test_100.json", "w"))
json.dump(hard,     open(f"{OUT}/test_hard50.json", "w"))
json.dump(dict(model=name, lora_r=16, lora_alpha=32, lora_dropout=0.05, lr_sft=2e-4, epochs=2,
               grpo=dict(steps=200, P=4, G=4, lr=1e-5, temp=1.0, max_new=512),
               passk=dict(N=64, temp=0.6, top_p=0.95, max_new=512, seed_base=10000),
               seed=0), open(f"{OUT}/settings.json", "w"), indent=1)
for f in ["base_512_results.json","rollout_sft_results.json","sft_grpo_100_results.json"]:
    if os.path.exists(f"{OUT}/{f}"): shutil.copy(f"{OUT}/{f}", f"{OUT}/keep_{f}")  # protect from overwrite

# %% notebook cell 43
test_all = json.load(open(f"{OUT}/test_100.json")); test = json.load(open(f"{OUT}/test_hard50.json"))
base_rows = json.load(open(f"{OUT}/keep_base_512_results.json"))
new_rows  = json.load(open(f"{OUT}/keep_rollout_sft_results.json"))
grpo100   = json.load(open(f"{OUT}/keep_sft_grpo_100_results.json"))
# the load-model cell, then PeftModel.from_pretrained for lora_grpo + load_adapter for lora_rollout

# %% notebook cell 44
hq = {e["question"] for e in hard}
print(sum(r["strict"] for r in grpo100 if r["q"] in hq), "/ 50   (expected 28)")

# %% notebook cell 45
test = t[100:600]            # `t` is the shuffled full test list from your earlier cell; these are unseen
with model.disable_adapter(): b500 = evaluate("base_500")
model.set_adapter("sft_rollout"); s500 = evaluate("sft_500")
model.set_adapter("default");     g500 = evaluate("grpo_500")
test = hard                  # restore for pass@k

# %% notebook cell 46
from scipy.stats import binomtest
for k in ("strict", "lenient"):
    for name, X in [("sft", s500), ("grpo", g500)]:
        lost = sum(a[k] and not b[k] for a, b in zip(b500, X))
        won  = sum(b[k] and not a[k] for a, b in zip(b500, X))
        print(k, name, "vs base: lost", lost, "won", won, binomtest(lost, lost+won, .5).pvalue)

# %% notebook cell 47
for n, r in [("base_500", b500), ("sft_500", s500), ("grpo_500", g500)]:
    json.dump(r, open(f"{OUT}/{n}_results.json", "w"))

# %% notebook cell 48
# ---- Save the Phase 2.3 aggregate numbers exactly as printed in the notebook outputs (NOT per-problem files) ----
import json
summary = {
  "note": "Aggregate values copied from the saved notebook outputs. The per-problem result files for the 500-problem runs and the "
          "GRPO 100-problem run were lost in session resets and are not reconstructed. Greedy decoding, max 512 new tokens, "
          "strict = right answer AND <think>/<answer> format.",
  "100_problems": {
    "base":        {"format": 0.92, "strict": 0.55, "lenient": 0.59, "avg_tokens": 179.31},
    "rollout_sft": {"format": 0.98, "strict": 0.59, "lenient": 0.59, "avg_tokens": 200.2},
    "sft_grpo":    {"format": 0.98, "strict": 0.62, "lenient": 0.62, "avg_tokens": 207.67},
  },
  "500_unseen_problems": {
    "base_500":    {"format": 0.892, "strict": 0.558, "lenient": 0.608, "avg_tokens": 182.664},
    "sft_500":     {"format": 0.99,  "strict": 0.582, "lenient": 0.582, "avg_tokens": 190.764},
    "grpo_500":    {"format": 0.99,  "strict": 0.656, "lenient": 0.656, "avg_tokens": 201.424},
  },
  "paired_exact_binomial_vs_base_500": {
    "strict":  {"sft":  {"lost": 65, "won": 77, "p": 0.35599982591510815}, "grpo": {"lost": 48, "won": 97, "p": 5.777411800528588e-05}},
    "lenient": {"sft":  {"lost": 76, "won": 63, "p": 0.30875256919282734}, "grpo": {"lost": 51, "won": 75, "p": 0.040035759356284055}},
  },
  "first_sft_on_gold_traces_100_problems_350_token_cap": {
    "base": {"strict": 0.50, "lenient": 0.55, "format": 0.89, "avg_tokens": 182.0},
    "sft_gold": {"strict": 0.45, "lenient": 0.45, "format": 1.00, "avg_tokens": 101.2},
    "paired_strict": {"lost": 23, "won": 18, "p": 0.533}, "paired_lenient": {"lost": 25, "won": 15, "p": 0.154},
    "note": "different 100-problem set from test_100.json (14/100 overlap)"
  },
}
json.dump(summary, open("/kaggle/working/lrm/phase2_3_summary.json", "w"), indent=1)
print("saved /kaggle/working/lrm/phase2_3_summary.json")

# %% notebook cell 49
# torchao guard: peft only needs it for torchao-quantized models; we use plain fp16 LoRA
import peft.import_utils as _iu
import peft.tuners.lora.torchao as _lt
_iu.is_torchao_available = lambda: False
_lt.is_torchao_available = lambda: False
try:
    import peft.utils.quantization_utils as _qu
    _qu.is_torchao_available = lambda: False
except Exception:
    pass
print("torchao check disabled for peft")

# %% notebook cell 50
# ---- REGENERATE the missing Phase-2 result files (GPU, resumable): sft_grpo_100, base_500, sft_500, grpo_500 ----
# Same code path as the original evaluation: greedy decoding, max 512 new tokens, batch size 20, same prompts, same seed-0 splits.
# Run RESTORE v2 first. Needs: GPU on, Internet on (GSM8K + base model download).
import os, re, json, random, time, torch
from contextlib import nullcontext
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

OUT  = "/kaggle/working/lrm"
name = "Qwen/Qwen2.5-1.5B-Instruct"
assert torch.cuda.is_available(), "Turn on a GPU: Session options -> Accelerator"
for need in ("lora_grpo", "lora_rollout"):
    assert os.path.exists(f"{OUT}/{need}/adapter_model.safetensors"), f"run RESTORE v2 first ({need} is missing)"

INSTR = "\nThink step by step inside <think></think>, then give only the final number inside <answer></answer>."
gsm = load_dataset("openai/gsm8k", "main")
def items(split):
    out = []
    for ex in gsm[split]:
        gold = ex["answer"].split("####")[1].strip().replace(",", "")
        if re.fullmatch(r"-?\d+", gold):
            out.append(dict(question=ex["question"], prompt=ex["question"] + INSTR, gold=gold))
    return out

random.seed(0)                                   # same seed and call order as the original runs
pool = items("train"); random.shuffle(pool)
t = items("test");     random.shuffle(t)
test_all, test_500 = t[:100], t[100:600]
saved = json.load(open(f"{OUT}/test_100.json"))
assert {e["question"] for e in saved} == {e["question"] for e in test_all}, "test split differs from the original 100"
assert len(test_500) == 500

tok = AutoTokenizer.from_pretrained(name, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
model = PeftModel.from_pretrained(model, f"{OUT}/lora_grpo", adapter_name="default")        # default = SFT->GRPO
model.load_adapter(f"{OUT}/lora_rollout", adapter_name="sft_rollout")                       # rollout-SFT
model.eval(); model.config.use_cache = True

PATTERN = re.compile(r"<think>.*?</think>\s*<answer>(.*?)</answer>", re.DOTALL)
def last_number(s):
    n = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(n[-1]) if n else None

def generate(batch, max_new=512, **kw):
    texts = [tok.apply_chat_template([{"role": "user", "content": e["prompt"]}],
             tokenize=False, add_generation_prompt=True) for e in batch]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, **kw)
    return out[:, enc.input_ids.shape[1]:]

def evaluate(label, adapter, data, bs=20):
    path = f"{OUT}/{label}_results.json"
    if os.path.exists(path) and len(json.load(open(path))) == len(data):
        print(label, "already regenerated -> skipped"); return
    t0, rows = time.time(), []
    if adapter is not None: model.set_adapter(adapter)
    with (model.disable_adapter() if adapter is None else nullcontext()):
        for i in range(0, len(data), bs):
            batch = data[i:i + bs]
            for e, g in zip(batch, generate(batch, do_sample=False)):
                text = tok.decode(g, skip_special_tokens=True)
                m = PATTERN.search(text)
                right = last_number(m.group(1) if m else text) == float(e["gold"])
                rows.append(dict(q=e["question"], gold=e["gold"], text=text,
                                 tokens=int((g != tok.pad_token_id).sum()),
                                 fmt=bool(m), strict=bool(m) and right, lenient=right))
            print(f"  {label}: {len(rows)}/{len(data)}  [{time.time()-t0:.0f}s]")
    json.dump(rows, open(path, "w"))
    print(f"{label}: saved {len(rows)} rows ->", path)

JOBS = [("sft_grpo_100", "default",     test_all),     # 100 problems, SFT->GRPO
        ("base_500",     None,          test_500),     # 500 unseen problems
        ("sft_500",      "sft_rollout", test_500),
        ("grpo_500",     "default",     test_500)]
for label, adapter, data in JOBS:
    evaluate(label, adapter, data)

# %% notebook cell 51
import glob, shutil, os
os.makedirs("/kaggle/working/lrm", exist_ok=True)
names = {"sft_grpo_100_results.json", "base_500_results.json", "sft_500_results.json", "grpo_500_results.json"}
for p in glob.glob("/kaggle/input/**/*.json", recursive=True):
    n = os.path.basename(p).replace("__1_", "")
    if n in names:
        shutil.copy(p, f"/kaggle/working/lrm/{n}"); print("copied", n)

# %% notebook cell 52
# ---- report: compare the regenerated files with the aggregates printed in the original run; write settings.json; zip for download ----
import os, json, zipfile
from scipy.stats import binomtest
try:
    from IPython.display import FileLink, display
except Exception:
    FileLink = display = lambda *a, **k: None
OUT = "/kaggle/working/lrm"
name = "Qwen/Qwen2.5-1.5B-Instruct"

json.dump(dict(model=name, lora_r=16, lora_alpha=32, lora_dropout=0.05, lr_sft=2e-4, epochs=2,
               grpo=dict(steps=200, P=4, G=4, lr=1e-5, temp=1.0, max_new=512),
               passk=dict(N=64, temp=0.6, top_p=0.95, max_new=512, seed_base=10000),
               seed=0), open(f"{OUT}/settings.json", "w"), indent=1)

ORIG = {   # aggregates printed in the original notebook run
    "sft_grpo_100": dict(fmt=.98,  strict=.62,  lenient=.62,  tokens=207.67),
    "base_500":     dict(fmt=.892, strict=.558, lenient=.608, tokens=182.664),
    "sft_500":      dict(fmt=.99,  strict=.582, lenient=.582, tokens=190.764),
    "grpo_500":     dict(fmt=.99,  strict=.656, lenient=.656, tokens=201.424),
}
ORIG_TESTS = {("sft", "strict"): (65, 77), ("grpo", "strict"): (48, 97),
              ("sft", "lenient"): (76, 63), ("grpo", "lenient"): (51, 75)}

R = {}
for label in ORIG:
    p = f"{OUT}/{label}_results.json"
    if os.path.exists(p): R[label] = json.load(open(p))
    else: print("MISSING:", p)

def agg(rows):
    n = len(rows)
    return dict(fmt=sum(r["fmt"] for r in rows) / n, strict=sum(r["strict"] for r in rows) / n,
                lenient=sum(r["lenient"] for r in rows) / n, tokens=sum(r["tokens"] for r in rows) / n)

print(f"{'file':14s} {'n':>4s} | {'strict new / orig':>19s} {'lenient new / orig':>20s} {'format new / orig':>19s} {'tokens new / orig':>20s}")
worst_pp, worst_tok = 0.0, 0.0
for label, rows in R.items():
    a, o = agg(rows), ORIG[label]
    worst_pp = max(worst_pp, *(abs(a[k] - o[k]) * 100 for k in ("strict", "lenient", "fmt")))
    worst_tok = max(worst_tok, abs(a["tokens"] - o["tokens"]))
    print(f"{label:14s} {len(rows):4d} | {100*a['strict']:8.1f} / {100*o['strict']:5.1f}   {100*a['lenient']:9.1f} / {100*o['lenient']:5.1f}   "
          f"{100*a['fmt']:8.1f} / {100*o['fmt']:5.1f}   {a['tokens']:9.1f} / {o['tokens']:6.1f}")

if all(k in R for k in ("base_500", "sft_500", "grpo_500")):
    print("\nPaired exact binomial vs base on the 500 set (new lost/won p | original lost/won):")
    B = {r["q"]: r for r in R["base_500"]}
    for key in ("strict", "lenient"):
        for who, label in (("sft", "sft_500"), ("grpo", "grpo_500")):
            X = {r["q"]: r for r in R[label]}
            lost = sum(B[q][key] and not X[q][key] for q in B)
            won = sum(X[q][key] and not B[q][key] for q in B)
            p = binomtest(lost, lost + won, 0.5).pvalue if lost + won else 1.0
            ol, ow = ORIG_TESTS[(who, key)]
            print(f"  {key:7s} {who:4s}: lost {lost:3d} won {won:3d} p={p:.4g}   | original: lost {ol} won {ow}")

print(f"\nlargest difference vs original: {worst_pp:.1f} percentage points, {worst_tok:.1f} tokens")
if not R:
    print("-> NOTHING COMPARED: no result files found")
elif len(R) < len(ORIG):
    print(f"-> PARTIAL: only {sorted(R)} were compared")
elif worst_pp <= 1.0 and worst_tok <= 3:
    print("-> REPRODUCED closely: keep the original table and cite these files as the raw data.")
else:
    print("-> DIFFERS: use the regenerated numbers and p-values printed above everywhere, and say in the paper that the files were regenerated.")

zp = "/kaggle/working/phase2_regenerated_files.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in [f"{l}_results.json" for l in ORIG] + ["settings.json"]:
        if os.path.exists(f"{OUT}/{f}"): z.write(f"{OUT}/{f}", f)
print("\nsaved", zp, "-> download it now"); display(FileLink("phase2_regenerated_files.zip"))

# %% notebook cell 54
import os, zipfile
print("Files are in:", OUT, os.listdir(OUT))

ZIP = "/kaggle/working/adapters.zip" if os.path.exists("/kaggle/working") else "/content/adapters.zip"
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for d, _, fs in os.walk(OUT):
        for f in fs:
            p = os.path.join(d, f); z.write(p, os.path.relpath(p, OUT))
print("zip:", ZIP, round(os.path.getsize(ZIP) / 1e6), "MB")

if os.path.exists("/content") and not os.path.exists("/kaggle"):
    from google.colab import files; files.download(ZIP)
