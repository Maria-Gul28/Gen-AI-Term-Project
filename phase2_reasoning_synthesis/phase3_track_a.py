# %% notebook cell 57
# ---- Cell 1 (Kaggle version): setup, paths, clone (safe to re-run) ----
import os, sys, json, time, subprocess, platform
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SAVE_DIR = "/kaggle/working/rlvr_repro"
os.makedirs(SAVE_DIR, exist_ok=True)

REPO = "/kaggle/working/limit-of-RLVR"
if not os.path.exists(REPO):
    pass  # notebook command: get_ipython().system(f"git clone -q https://github.com/LeapLabTHU/limit-of-RLVR.git {REPO}")
    pass  # notebook command: get_ipython().system(f"git -C {REPO} checkout -q 79c348f4543330bb78b01a5332df09fea2700f70")
EVAL_DIR = f"{REPO}/math/examples/math_eval"
COMMIT = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"]).decode().strip()

import torch, transformers
print("python      :", platform.python_version())
print("torch       :", torch.__version__, "| cuda:", torch.cuda.is_available())
print("transformers:", transformers.__version__)
print("repo commit :", COMMIT)
pass  # notebook command: get_ipython().system("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
print("results will be saved to:", SAVE_DIR)
if not torch.cuda.is_available():
    raise RuntimeError("No GPU attached. Session options -> Accelerator -> GPU T4, then restart and run again.")

# %% notebook cell 58
# ---- Cell 2: install ONLY what the evaluation scripts import (do not run the repo's requirements.txt) ----
pass  # notebook command: get_ipython().system("pip uninstall -y -q latex2sympy2")
pass  # notebook command: get_ipython().system(f"cd {EVAL_DIR}/latex2sympy && pip install -q -e . --use-pep517 --no-deps")
pass  # notebook command: get_ipython().system("""pip install -q Pebble timeout-decorator jieba regex word2number "antlr4-python3-runtime==4.11.1" tqdm pandas packaging accelerate""")

# check in a FRESH process started from the harness folder (the running kernel cannot see a package installed a moment ago)
CHECK = ("import sys; sys.path.insert(0, '.')\n"
         "import sympy\n"
         "from grader import math_equal\n"
         "from parser import extract_answer\n"
         "print('harness imports OK | sympy', sympy.__version__, '| math_equal(18,18) =', math_equal('18', '18'),"
         " '| extract_answer ->', repr(extract_answer('so the answer is 42.', 'gsm8k')))\n")
open("/content/check_harness.py", "w").write(CHECK)
pass  # notebook command: get_ipython().system(f"cd {EVAL_DIR} && python /content/check_harness.py 2>&1 | grep -v Warning | tail -5")

# %% notebook cell 59
# ---- Cell 3: apply the small, documented patches to the official code (idempotent: safe to re-run) ----
import re, pathlib
ROOT = pathlib.Path(EVAL_DIR)
ME, MU = ROOT / "math_eval.py", ROOT / "model_utils.py"

def patch(path, old, new, regex=False, marker=None):
    s = path.read_text()
    if marker and marker in s:
        print("already patched:", marker); return
    if regex:
        pat = re.compile(old); assert pat.search(s), f"not found in {path.name}: {old[:50]}"
        s = pat.sub(lambda m: new, s, count=1)
    else:
        assert old in s, f"not found in {path.name}: {old[:50]}"
        s = s.replace(old, new, 1)
    path.write_text(s); print("patched:", path.name, "->", (marker or new[:40]).strip())

# P1. vLLM is optional (T4 + HF generation path)
patch(ME, "from vllm import LLM, SamplingParams",
      "try:\n    from vllm import LLM, SamplingParams\nexcept ImportError:\n    LLM = SamplingParams = None   # HF path used instead",
      marker="HF path used instead")

# P2. upstream runs `rm -rf <model path>` right after loading; remove it (it would erase a local model/adapter folder)
patch(ME, 'os.system(f"rm -rf {args.model_name_or_path}")',
      'pass  # PATCHED: upstream ran rm -rf on the model path here', marker="PATCHED: upstream ran rm -rf")

# P3. HF path: use temperature/top_p and return n_sampling samples per prompt
new_call = '''n_s = args.n_sampling   # PATCHED: HF sampling
            same = n_s > 1 and len(prompts) % n_s == 0 and all(
                prompts[i * n_s:(i + 1) * n_s] == [prompts[i * n_s]] * n_s
                for i in range(len(prompts) // n_s))
            gen_kw = dict(do_sample=True, temperature=args.temperature, top_p=args.top_p) if args.temperature > 0 else {}
            outputs_text = generate_completions(
                model=llm, tokenizer=tokenizer,
                prompts=prompts[::n_s] if same else prompts,
                max_new_tokens=args.max_tokens_per_call,
                batch_size=1,
                stop_id_sequences=stop_words,
                num_return_sequences=n_s if same else 1,
                **gen_kw,
            )'''
patch(ME, r"outputs_text = generate_completions\(\s*model=llm,\s*tokenizer=tokenizer,\s*prompts=prompts,\s*max_new_tokens=args\.max_tokens_per_call,\s*batch_size=16,\s*stop_id_sequences=stop_words,\s*\)",
      new_call, regex=True, marker="PATCHED: HF sampling")

# P4. model_utils: dtype chosen by the EVAL_DTYPE env var (upstream forces fp16), version-safe kwarg, re-tie check
patch(MU, "import torch\nimport tqdm\n",
      '''import os
import torch
import tqdm


def _dtype_kwargs():  # PATCHED: dtype
    import transformers
    from packaging import version
    key = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"
    return {key: getattr(torch, os.environ.get("EVAL_DTYPE", "float16"))}
''', marker="PATCHED: dtype")
patch(MU, "torch_dtype=torch.float16,", "**_dtype_kwargs(),", marker="**_dtype_kwargs(),")
patch(MU, "        if load_in_half:\n            model = model.half()",
      '''        if load_in_half and os.environ.get("EVAL_DTYPE", "float16") == "float16":
            model = model.half()
        out_emb = model.get_output_embeddings()   # PATCHED: re-tie if a library version left lm_head untied
        if getattr(model.config, "tie_word_embeddings", False) and out_emb is not None \\
                and model.get_input_embeddings().weight.data_ptr() != out_emb.weight.data_ptr():
            model.tie_weights(); print("re-tied lm_head to embeddings")''',
      marker="PATCHED: re-tie")

import py_compile
for f in (ME, MU): py_compile.compile(str(f), doraise=True)
print("both files compile")

# %% notebook cell 61
import gc, json, torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from packaging import version

CANDIDATES = [("Qwen/Qwen2.5-1.5B-Instruct", "float16")]

def boxed_prompt(q):   # exactly the repo's `qwen-boxed` template
    return ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
            "<|im_start|>assistant\n")

def load_model(name, dtype):
    key = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"
    return AutoModelForCausalLM.from_pretrained(name, **{key: dtype}).cuda().eval()

@torch.no_grad()
def probe(name, dtype_name):
    tok = AutoTokenizer.from_pretrained(name)
    m = load_model(name, getattr(torch, dtype_name))
    weights_ok = all(torch.isfinite(p).all().item() for p in m.parameters())
    enc = tok(boxed_prompt("What is 15 + 27?"), return_tensors="pt").to("cuda")
    logits_ok = torch.isfinite(m(**enc).logits).all().item()
    gen = m.generate(**enc, do_sample=False, max_new_tokens=300)     # 300 tokens: this model explains at length before answering
    text = tok.decode(gen[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
    del m, gen; gc.collect(); torch.cuda.empty_cache()
    return dict(model=name, dtype=dtype_name, weights_finite=weights_ok, logits_finite=logits_ok,
                answer_42=("42" in text), sample=text[-200:])

results, MODEL, DTYPE = [], None, None
for name, dt in CANDIDATES:
    r = probe(name, dt); results.append(r)
    ok = r["weights_finite"] and r["logits_finite"] and r["answer_42"]
    print(("PASS " if ok else "FAIL "), {k: v for k, v in r.items() if k != "sample"})
    print("      end of answer:", repr(r["sample"]))
    if ok: MODEL, DTYPE = name, dt; break

if MODEL is None:
    raise RuntimeError("Probe failed. Send me the FAIL line above.")
print(f"\nUsing MODEL={MODEL}  DTYPE={DTYPE}")
json.dump(dict(model=MODEL, dtype=DTYPE, probes=results), open(f"{SAVE_DIR}/probe.json", "w"), indent=1)

# %% notebook cell 62
# ---- Cell 4b (optional diagnostic, ~3 min): why did the plain base model fail? ----
name = "Qwen/Qwen2.5-1.5B"
tok = AutoTokenizer.from_pretrained(name); m = load_model(name, torch.float16)
prompts = {"chat tokens (what the repo's qwen-boxed uses)": boxed_prompt("What is 15 + 27?"),
           "plain text, no chat tokens": "Question: What is 15 + 27?\nAnswer: Let's think step by step."}
with torch.no_grad():
    for label, p in prompts.items():
        enc = tok(p, return_tensors="pt").to("cuda")
        g = m.generate(**enc, do_sample=False, max_new_tokens=60)
        print("###", label, "\n", repr(tok.decode(g[0, enc.input_ids.shape[1]:], skip_special_tokens=True)), "\n")
del m; gc.collect(); torch.cuda.empty_cache()

# %% notebook cell 63
# ---- Cell 5: helper that runs the official math_eval.py (streams its log into the cell) ----
def run_eval(out_dir, n_problems, n_sampling, start=0, end=-1, max_tokens=1024, temp=0.6, top_p=0.95, seed=1, overwrite=False):
    cmd = (f"cd {EVAL_DIR} && EVAL_DTYPE={DTYPE} CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false "
           f"python -u math_eval.py --model_name_or_path {MODEL} --use_safetensors --data_names gsm8k "
           f"--output_dir {out_dir} --split test --prompt_type qwen-boxed --num_test_sample {n_problems} "
           f"--max_tokens_per_call {max_tokens} --seed {seed} --temperature {temp} --top_p {top_p} "
           f"--n_sampling {n_sampling} --start {start} --end {end} --save_outputs "
           + ("--overwrite" if overwrite else ""))
    pass  # notebook command: get_ipython().system(cmd)

OUT_SMOKE = "/content/rlvr_out/smoke"
run_eval(OUT_SMOKE, n_problems=10, n_sampling=4, max_tokens=512, overwrite=True)

# %% notebook cell 64
# ---- Cell 6: smoke-test check: are the generations sane? ----
import glob
f = glob.glob(f"{OUT_SMOKE}/gsm8k/*_metrics.json")[0]
m = json.load(open(f)); print({k: m[k] for k in ("num_samples", "num_scores", "acc", "empty_samples", "pass@k")}, "| minutes:", m.get("time_use_in_minite"))
rows = [json.loads(l) for l in open(f.replace("_metrics.json", ".jsonl"))]
for r in rows[:3]:
    print("=" * 70); print("GOLD:", r["gt"], "| PRED:", r["pred"], "| SCORE:", r["score"])
    print(repr(r["code"][0][:350]))
if m["acc"] < 25:
    print("\nSTOP: accuracy this low means the model is still producing garbage. Go back to Cell 4 (try another candidate with FORCE_CHOICE) before spending hours on the main run.")
else:
    print("\nLooks sane. Note the time above (10 problems x 4 samples) to plan the main run.")

# %% notebook cell 65
# ---- Cell 7: main run, in chunks of CHUNK problems (resumable: finished chunks are skipped if you re-run) ----
N_PROBLEMS, N_SAMPLING, CHUNK = 50, 16, 10     # reduce N_PROBLEMS to 20 first if time is short
MAX_TOKENS, TEMP, TOP_P, SEED = 1024, 0.6, 0.95, 1
TAG = f"{MODEL.split('/')[-1]}_{DTYPE}_gsm8k_first{N_PROBLEMS}_n{N_SAMPLING}_T{TEMP}_seed{SEED}"
OUT_MAIN = f"/content/rlvr_out/{TAG}"

t0 = time.time()
for s in range(0, N_PROBLEMS, CHUNK):
    e = min(s + CHUNK, N_PROBLEMS)
    print(f"\n##### chunk {s}-{e}  (elapsed {(time.time()-t0)/60:.1f} min)")
    run_eval(OUT_MAIN, n_problems=N_PROBLEMS, n_sampling=N_SAMPLING, start=s, end=e,
             max_tokens=MAX_TOKENS, temp=TEMP, top_p=TOP_P, seed=SEED)
    pass  # notebook command: get_ipython().system(f"mkdir -p {SAVE_DIR}/{TAG} && cp -r {OUT_MAIN}/gsm8k {SAVE_DIR}/{TAG}/")   # back up after every chunk
print(f"\nDONE in {(time.time()-t0)/60:.1f} min. Outputs backed up to {SAVE_DIR}/{TAG}")

# %% notebook cell 66
# ---- Cell 8: merge chunks, compute pass@k, plot, save ----
import glob, numpy as np, matplotlib.pyplot as plt
from math import comb

def pass_at_k(n, c, k):                         # unbiased estimator (Chen et al. 2021)
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)
def pass_at_k_repo(n, c, k):                    # the formula written in the repo's math/pass@k.py
    return 1.0 if n - c < k else 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

by_idx = {}
for fp in sorted(glob.glob(f"{OUT_MAIN}/gsm8k/*.jsonl")):          # chunk files overlap, so de-duplicate by problem idx
    for line in open(fp):
        r = json.loads(line); by_idx[r["idx"]] = r
idxs = sorted(by_idx)
print(f"problems merged: {len(idxs)} / {N_PROBLEMS}")
assert all(len(by_idx[i]["score"]) == N_SAMPLING for i in idxs), "some problems have the wrong number of samples"

correct = np.array([sum(by_idx[i]["score"]) for i in idxs])
KS = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= N_SAMPLING]
curve = {k: float(np.mean([pass_at_k(N_SAMPLING, c, k) for c in correct])) for k in KS}
assert all(abs(pass_at_k(N_SAMPLING, c, k) - pass_at_k_repo(N_SAMPLING, c, k)) < 1e-9 for c in correct for k in KS)   # same as repo formula

empty = np.mean([p == "" for i in idxs for p in by_idx[i]["pred"]])
avg_chars = np.mean([len(c) for i in idxs for c in by_idx[i]["code"]])
print(f"\nmodel {MODEL} ({DTYPE}) | n={N_SAMPLING} per problem | T={TEMP}, top_p={TOP_P}")
print("k       : " + "  ".join(f"{k:>6d}" for k in KS))
print("pass@k  : " + "  ".join(f"{100*curve[k]:6.1f}" for k in KS) + "   (%)")
print(f"mean accuracy (= pass@1): {100*curve[1]:.1f}% | empty-prediction rate: {100*empty:.1f}% | avg generation length: {avg_chars:.0f} chars")
print(f"problems solved at least once in {N_SAMPLING} tries: {int((correct>0).sum())}/{len(idxs)} | never solved: {int((correct==0).sum())}")

plt.figure(figsize=(5, 3.5)); plt.plot(KS, [100*curve[k] for k in KS], "o-")
plt.xscale("log", base=2); plt.xticks(KS, KS); plt.xlabel("k"); plt.ylabel("pass@k (%)")
plt.title(f"{MODEL.split('/')[-1]} on GSM8K (first {len(idxs)})"); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/{TAG}_passk.png", dpi=200); plt.show()

summary = dict(tag=TAG, model=MODEL, dtype=DTYPE, repo_commit=COMMIT, transformers=transformers.__version__, torch=torch.__version__,
               n_problems=len(idxs), n_sampling=N_SAMPLING, temperature=TEMP, top_p=TOP_P, max_tokens=MAX_TOKENS, seed=SEED,
               prompt_type="qwen-boxed", generation="HF generate (vLLM not used)", pass_at_k=curve,
               empty_pred_rate=float(empty), solved_at_least_once=int((correct > 0).sum()), per_problem_correct=correct.tolist())
json.dump(summary, open(f"{SAVE_DIR}/{TAG}_summary.json", "w"), indent=1)
print("saved:", f"{SAVE_DIR}/{TAG}_summary.json")

# %% notebook cell 67
# ---- Cell 9: log environment, frozen requirements and the patch diff for the 3.2 reproduction (Kaggle) ----
import os, sys, json, platform, subprocess, torch, transformers

SAVE_DIR = "/kaggle/working/rlvr_repro"
REPO     = "/kaggle/working/limit-of-RLVR"
os.makedirs(SAVE_DIR, exist_ok=True)

COMMIT = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"]).decode().strip()
MODEL_ = globals().get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
DTYPE_ = globals().get("DTYPE", "float16")

env = dict(platform="Kaggle", gpu=torch.cuda.get_device_name(0),
           python=platform.python_version(), torch=torch.__version__,
           transformers=transformers.__version__, repo_commit=COMMIT,
           model=MODEL_, dtype=DTYPE_)
json.dump(env, open(f"{SAVE_DIR}/environment_kaggle.json", "w"), indent=1)

freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
open(f"{SAVE_DIR}/requirements_frozen_kaggle.txt", "w").write(freeze)

diff = subprocess.run(["git", "-C", REPO, "diff"], capture_output=True, text=True).stdout
open(f"{SAVE_DIR}/limit_of_rlvr_patches.diff", "w").write(diff)

print(json.dumps(env, indent=1))
print(f"\nrequirements lines : {len(freeze.splitlines())}")
print(f"patch diff         : {len(diff.splitlines())} lines, touches:",
      sorted({l.split(' b/')[-1] for l in diff.splitlines() if l.startswith('diff --git')}))
assert len(diff) > 0, "git diff is empty: the patches are not in the repo working tree"
print("\nfiles in", SAVE_DIR)
for f in sorted(os.listdir(SAVE_DIR)):
    p = f"{SAVE_DIR}/{f}"
    print(f"  {f}  ({os.path.getsize(p)/1024:.1f} KB)" if os.path.isfile(p) else f"  {f}/")

# %% notebook cell 69
import os, json, time, math, numpy as np, torch
from contextlib import nullcontext

model.eval(); model.config.use_cache = True
model.load_adapter(f"{OUT}/lora_rollout", adapter_name="sft_rollout")
ADAPTER = {"sft_grpo": "default", "sft_rollout": "sft_rollout"}   # "default" = your GRPO adapter
MODELS = ["base", "sft_rollout", "sft_grpo"]
N, TEMP, TOP_P, MAX_NEW = 64, 0.6, 0.95, 512
N_PROBLEMS = 3          # time it with 3 first, then set to 100

def use(label):
    if label == "base": return model.disable_adapter()
    model.set_adapter(ADAPTER[label]); return nullcontext()

def sample(label, idx):
    e = test[idx]
    text = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}], tokenize=False, add_generation_prompt=True)
    enc = tok([text], return_tensors="pt").to("cuda")
    torch.manual_seed(10_000 + idx)
    with use(label), torch.no_grad():
        seq = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP,
                             top_p=TOP_P, num_return_sequences=N, use_cache=True)
    ok, fmt, toks = [], [], []
    for g in seq[:, enc.input_ids.shape[1]:]:
        t = tok.decode(g, skip_special_tokens=True)
        m = PATTERN.search(t)
        ok.append(last_number(m.group(1) if m else t) == float(e["gold"]))
        fmt.append(bool(m)); toks.append(int((g != tok.pad_token_id).sum()))
    return dict(ok=ok, fmt=fmt, tokens=toks)

# %% notebook cell 70
for label in MODELS:
    path = f"{OUT}/samples_{label}.json"
    done = json.load(open(path)) if os.path.exists(path) else {}
    t0 = time.time()
    for idx in range(N_PROBLEMS):
        if str(idx) in done: continue
        done[str(idx)] = sample(label, idx)
        json.dump(done, open(path, "w"))
        print(f"{label}: {idx+1}/{N_PROBLEMS}  {time.time()-t0:.0f}s")

# %% notebook cell 71
import matplotlib.pyplot as plt
from math import comb
def pass_at_k(n, c, k): return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)
KS = [1, 2, 4, 8, 16, 32, 64]; R = {}
for label in MODELS:
    d = json.load(open(f"{OUT}/samples_{label}.json")); ids = sorted(d, key=int)
    c = [sum(d[i]["ok"]) for i in ids]
    R[label] = dict(curve={k: np.mean([pass_at_k(N, ci, k) for ci in c]) for k in KS},
                    tokens=np.mean([np.mean(d[i]["tokens"]) for i in ids]))
b64 = R["base"]["curve"][64]
print("model        pass@1  pass@4  pass@16 pass@64 tokens  dSE(64)")
for l in MODELS:
    cv = R[l]["curve"]; print(f"{l:12s} {cv[1]:.3f}  {cv[4]:.3f}  {cv[16]:.3f}  {cv[64]:.3f}  {R[l]['tokens']:.0f}   {b64-cv[1]:.3f}")
for l in MODELS: plt.plot(KS, [R[l]["curve"][k] for k in KS], marker="o", label=l)
plt.xscale("log", base=2); plt.xticks(KS, KS); plt.xlabel("k"); plt.ylabel("pass@k"); plt.legend(); plt.grid(alpha=.3)
plt.savefig(f"{OUT}/passk_curve.png", dpi=200); plt.show()

# %% notebook cell 72
for l in MODELS:
    p = f"{OUT}/samples_{l}.json"
    if os.path.exists(p): os.remove(p)

steps = {ex["question"]: ex["answer"].split("####")[0].count("\n") + 1 for ex in gsm["test"]}
test_all = test
order = sorted(range(len(test_all)), key=lambda i: -steps[test_all[i]["question"]])
test = [test_all[i] for i in order[:50]]     # the 50 problems with the longest gold solutions
N_PROBLEMS = 50

# %% notebook cell 74
import os, shutil, zipfile, glob

ROOT = "/kaggle/input"

# 1. Unzip any zip that Kaggle did not auto-extract
for z in glob.glob(f"{ROOT}/**/*.zip", recursive=True):
    print("unzipping", z)
    zipfile.ZipFile(z).extractall("/kaggle/working/_unz")

# 2. Find every adapter folder (contains adapter_config.json)
found = {}
for base in (ROOT, "/kaggle/working/_unz"):
    for d, _, files in os.walk(base):
        if "adapter_config.json" in files:
            found[os.path.basename(d)] = d
print("adapters found:", found)

# 3. Copy to the locations the notebook uses
os.makedirs("/kaggle/working/lrm", exist_ok=True)
targets = {
    "lora_sft": "/kaggle/working/lora_sft",
    "lora_rollout": "/kaggle/working/lrm/lora_rollout",
    "lora_grpo": "/kaggle/working/lrm/lora_grpo",
}
for name, dst in targets.items():
    if name in found:
        shutil.copytree(found[name], dst, dirs_exist_ok=True)
        print("OK     ", name, "->", dst, os.listdir(dst))
    else:
        print("MISSING", name)

# 4. Any JSON files that came along
print("json:", glob.glob(f"{ROOT}/**/*.json", recursive=True) + glob.glob("/kaggle/working/_unz/**/*.json", recursive=True))

# %% notebook cell 75
pass  # notebook command: !pip uninstall -y -q torchao

# %% notebook cell 76
import os, re, json, random, time, math, numpy as np, torch
from contextlib import nullcontext
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# %% notebook cell 77

assert torch.cuda.is_available(), "Turn on a GPU: Session options -> Accelerator"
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

# Same seeds and call order as before, so the splits come out identical
random.seed(0)
pool = items("train"); random.shuffle(pool)
t = items("test");     random.shuffle(t)
test_all = t[:100]

# Safety check against your saved 100-problem results
saved_100 = json.load(open(f"{OUT}/test_100.json"))          # saved by the original run (restored from the backup)
assert {e["question"] for e in test_all} == {e["question"] for e in saved_100}, "test split does not match the original 100"

steps = {ex["question"]: ex["answer"].split("####")[0].count("\n") + 1 for ex in gsm["test"]}
order = sorted(range(100), key=lambda i: -steps[test_all[i]["question"]])
test = [test_all[i] for i in order[:50]]          # the 50 hardest (longest gold solutions)
json.dump(test_all, open(f"{OUT}/test_100.json", "w")); json.dump(test, open(f"{OUT}/test_hard50.json", "w"))

name = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
model = PeftModel.from_pretrained(model, f"{OUT}/lora_grpo")                 # adapter "default" = GRPO
model.load_adapter(f"{OUT}/lora_rollout", adapter_name="sft_rollout")       # rollout-SFT adapter
model.eval(); model.config.use_cache = True

def last_number(s):
    n = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(n[-1]) if n else None
PATTERN = re.compile(r"<think>.*?</think>\s*<answer>(.*?)</answer>", re.DOTALL)
print("ready:", len(test_all), "test,", len(test), "hard;", list(model.peft_config))

# %% notebook cell 78
ADAPTER = {"sft_grpo": "default", "sft_rollout": "sft_rollout"}
MODELS = ["base", "sft_rollout", "sft_grpo"]
N, TEMP, TOP_P, MAX_NEW, N_PROBLEMS = 64, 0.6, 0.95, 512, 50

def use(label):
    if label == "base": return model.disable_adapter()
    model.set_adapter(ADAPTER[label]); return nullcontext()

def sample(label, idx):
    e = test[idx]
    text = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}], tokenize=False, add_generation_prompt=True)
    enc = tok([text], return_tensors="pt").to("cuda")
    torch.manual_seed(10_000 + idx)
    with use(label), torch.no_grad():
        seq = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP,
                             top_p=TOP_P, num_return_sequences=N, use_cache=True)
    ok, fmt, toks = [], [], []
    for g in seq[:, enc.input_ids.shape[1]:]:
        tx = tok.decode(g, skip_special_tokens=True)
        m = PATTERN.search(tx)
        ok.append(last_number(m.group(1) if m else tx) == float(e["gold"]))
        fmt.append(bool(m)); toks.append(int((g != tok.pad_token_id).sum()))
    return dict(ok=ok, fmt=fmt, tokens=toks)

for label in MODELS:
    path = f"{OUT}/samples_{label}.json"
    done = json.load(open(path)) if os.path.exists(path) else {}
    t0 = time.time()
    for idx in range(N_PROBLEMS):
        if str(idx) in done: continue
        done[str(idx)] = sample(label, idx)
        json.dump(done, open(path, "w"))
        print(f"{label}: {idx+1}/{N_PROBLEMS}  {time.time()-t0:.0f}s")



# %% notebook cell 79
# ---- Item 1: pass@k, dSE, coverage, bootstrap CIs, token efficiency on hard-50 (reads files only, no GPU) ----
import os, json, numpy as np, matplotlib.pyplot as plt
from math import comb

OUT = "/kaggle/working/lrm"
ORDER = ["base", "sft_rollout", "sft_grpo", "pure_grpo"]          # pure_grpo is added automatically once its samples exist
MODELS = [m for m in ORDER if os.path.exists(f"{OUT}/samples_{m}.json")]
assert "base" in MODELS, "samples_base.json not found in " + OUT
print("models found:", MODELS)

# ---------- load ----------
raw = {m: json.load(open(f"{OUT}/samples_{m}.json")) for m in MODELS}
common = sorted(set.intersection(*[set(int(i) for i in raw[m]) for m in MODELS]))
for m in MODELS:
    missing = 50 - len(raw[m])
    if missing: print(f"WARNING: {m} has only {len(raw[m])}/50 problems (unfinished); analysing the {len(common)} common ones")
P = len(common)
ok  = {m: np.array([raw[m][str(i)]["ok"]     for i in common], dtype=bool) for m in MODELS}   # (P, n)
fmt = {m: np.array([raw[m][str(i)]["fmt"]    for i in common], dtype=bool) for m in MODELS}
tok = {m: np.array([raw[m][str(i)]["tokens"] for i in common], dtype=float) for m in MODELS}
n = ok["base"].shape[1]
assert all(ok[m].shape[1] == n for m in MODELS), "different number of samples per problem across models"
MAX_NEW = 512
print(f"problems: {P} | samples per problem: {n}")

# ---------- unbiased pass@k (Chen et al. 2021), per problem and k ----------
def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)
KS = list(range(1, n + 1))
PK = {m: np.array([[pass_at_k(n, int(c), k) for k in KS] for c in ok[m].sum(1)]) for m in MODELS}   # (P, n)
C  = {m: ok[m].sum(1) for m in MODELS}                                                              # correct count per problem

# ---------- bootstrap over PROBLEMS (paired: the same resampled problems for every model) ----------
rng = np.random.default_rng(0)
B = 2000
BI = rng.integers(0, P, size=(B, P))
def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

res = dict(N=n, n_problems=P, problems=common, models=MODELS, k_values=KS, bootstrap_resamples=B,
           curve={}, curve_ci={}, summary={})
for m in MODELS:
    mean_curve = PK[m].mean(0)
    res["curve"][m] = {str(k): float(mean_curve[k - 1]) for k in KS}
    boot = PK[m][BI].mean(1)                                # (B, n)
    res["curve_ci"][m] = {str(k): ci(boot[:, k - 1]) for k in KS}

# ---------- dSE, coverage, tokens ----------
b_p64_boot = PK["base"][BI][:, :, n - 1].mean(1)             # base pass@64, bootstrapped
b_p1_boot  = PK["base"][BI][:, :, 0].mean(1)
base_solved = C["base"] > 0
for m in MODELS:
    p1, pn = PK[m][:, 0].mean(), PK[m][:, n - 1].mean()
    p1_boot = PK[m][BI][:, :, 0].mean(1); pn_boot = PK[m][BI][:, :, n - 1].mean(1)
    dse = float(PK["base"][:, n - 1].mean() - p1)            # dSE = base pass@64 - model pass@1
    dse_boot = b_p64_boot - p1_boot
    solved = C[m] > 0
    lost   = [int(common[i]) for i in np.where(base_solved & ~solved)[0]]
    gained = [int(common[i]) for i in np.where(~base_solved & solved)[0]]
    tot_tok = tok[m].sum(); tot_ok = ok[m].sum()
    eff = 1000 * tot_ok / tot_tok
    eff_boot = 1000 * np.array([ok[m][b].sum() / tok[m][b].sum() for b in BI])
    d = dict(pass1=float(p1), pass1_ci=ci(p1_boot), pass64=float(pn), pass64_ci=ci(pn_boot),
             dSE64=dse, dSE64_ci=ci(dse_boot),
             coverage_solved=int(solved.sum()), never_solved=[int(common[i]) for i in np.where(~solved)[0]],
             coverage_lost_vs_base=lost, coverage_gained_vs_base=gained,
             format_rate=float(fmt[m].mean()), mean_tokens=float(tok[m].mean()),
             mean_tokens_correct=float(tok[m][ok[m]].mean()) if ok[m].any() else None,
             mean_tokens_incorrect=float(tok[m][~ok[m]].mean()) if (~ok[m]).any() else None,
             truncated_rate=float((tok[m] >= MAX_NEW).mean()),
             correct_per_1k_tokens=float(eff), correct_per_1k_tokens_ci=ci(eff_boot))
    if m != "base":    # paired differences vs base
        d["delta_pass1_vs_base"] = float(p1 - PK["base"][:, 0].mean())
        d["delta_pass1_vs_base_ci"] = ci(p1_boot - b_p1_boot)
        d["delta_pass64_vs_base"] = float(pn - PK["base"][:, n - 1].mean())
        d["delta_pass64_vs_base_ci"] = ci(pn_boot - b_p64_boot)
    res["summary"][m] = d

# ---------- saturation check on GSM8K hard-50 ----------
never_base = int((C["base"] == 0).sum())
res["saturation"] = dict(base_pass64=res["summary"]["base"]["pass64"], base_never_solved=never_base,
                         base_always_solved=int((C["base"] == n).sum()), saturated=bool(never_base <= 2))

json.dump(res, open(f"{OUT}/results_passk_hard50.json", "w"), indent=1)
print("saved:", f"{OUT}/results_passk_hard50.json")

# ---------- print tables ----------
def f(x, c): return f"{100*x:5.1f} [{100*c[0]:5.1f},{100*c[1]:5.1f}]"
print(f"\n{'model':12s} {'pass@1 (95% CI)':20s} {'pass@64 (95% CI)':20s} {'dSE(64) (95% CI)':20s}")
for m in MODELS:
    s = res["summary"][m]
    print(f"{m:12s} {f(s['pass1'], s['pass1_ci']):20s} {f(s['pass64'], s['pass64_ci']):20s} {f(s['dSE64'], s['dSE64_ci']):20s}")

print(f"\n{'model':12s} {'pass@4':>7s} {'pass@16':>8s} | {'solved@64':>9s} {'lost':>5s} {'gained':>6s} | {'fmt%':>5s} {'tokens':>7s} {'tok(ok)':>7s} {'trunc%':>6s} {'ok/1k tok (CI)':>20s}")
for m in MODELS:
    s = res["summary"][m]; cv = res["curve"][m]
    print(f"{m:12s} {100*cv['4']:7.1f} {100*cv['16']:8.1f} | {s['coverage_solved']:6d}/{P} {len(s['coverage_lost_vs_base']):5d} {len(s['coverage_gained_vs_base']):6d} | "
          f"{100*s['format_rate']:5.1f} {s['mean_tokens']:7.0f} {s['mean_tokens_correct']:7.0f} {100*s['truncated_rate']:6.1f} "
          f"{s['correct_per_1k_tokens']:7.2f} [{s['correct_per_1k_tokens_ci'][0]:.2f},{s['correct_per_1k_tokens_ci'][1]:.2f}]")

print("\nPaired difference vs base (percentage points, 95% bootstrap CI over problems):")
for m in MODELS[1:]:
    s = res["summary"][m]
    print(f"  {m:12s} pass@1 {100*s['delta_pass1_vs_base']:+5.1f} [{100*s['delta_pass1_vs_base_ci'][0]:+5.1f},{100*s['delta_pass1_vs_base_ci'][1]:+5.1f}]   "
          f"pass@64 {100*s['delta_pass64_vs_base']:+5.1f} [{100*s['delta_pass64_vs_base_ci'][0]:+5.1f},{100*s['delta_pass64_vs_base_ci'][1]:+5.1f}]")
for m in MODELS[1:]:
    s = res["summary"][m]
    print(f"  {m:12s} problems lost vs base (idx in hard-50): {s['coverage_lost_vs_base']} | gained: {s['coverage_gained_vs_base']}")

sat = res["saturation"]
print(f"\nSATURATION CHECK: base pass@64 = {100*sat['base_pass64']:.1f}% | base never solved {sat['base_never_solved']}/{P} | base solved 64/64: {sat['base_always_solved']}/{P}")
if sat["saturated"]:
    print("-> GSM8K hard-50 is (near) SATURATED for the base model: coverage differences are capped by the ceiling and a 'no coverage change' result is weak evidence.")
    print("   Fallback: MATH-500 Level 4-5 (tell me and I will write that sampling cell).")
else:
    print("-> Not saturated: base leaves room to lose or gain coverage, so pass@64 comparisons are informative.")

# ---------- plot ----------
colors = dict(base="tab:gray", sft_rollout="tab:blue", sft_grpo="tab:red", pure_grpo="tab:green")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for m in MODELS:
    mc = np.array([res["curve"][m][str(k)] for k in KS]) * 100
    lo = np.array([res["curve_ci"][m][str(k)][0] for k in KS]) * 100
    hi = np.array([res["curve_ci"][m][str(k)][1] for k in KS]) * 100
    ax[0].plot(KS, mc, label=m, color=colors[m]); ax[0].fill_between(KS, lo, hi, color=colors[m], alpha=.15)
ax[0].set_xscale("log", base=2); ax[0].set_xticks([1, 2, 4, 8, 16, 32, 64]); ax[0].set_xticklabels([1, 2, 4, 8, 16, 32, 64])
ax[0].set_xlabel("k"); ax[0].set_ylabel("pass@k (%)"); ax[0].set_title(f"pass@k on GSM8K hard-{P} (shaded: 95% bootstrap CI)")
ax[0].grid(alpha=.3); ax[0].legend()
vals = [res["summary"][m]["correct_per_1k_tokens"] for m in MODELS]
errs = np.array([[res["summary"][m]["correct_per_1k_tokens"] - res["summary"][m]["correct_per_1k_tokens_ci"][0],
                  res["summary"][m]["correct_per_1k_tokens_ci"][1] - res["summary"][m]["correct_per_1k_tokens"]] for m in MODELS]).T
ax[1].bar(MODELS, vals, yerr=errs, color=[colors[m] for m in MODELS], capsize=4)
ax[1].set_ylabel("correct samples per 1k generated tokens"); ax[1].set_title("token efficiency"); ax[1].grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(f"{OUT}/results_passk_hard50.png", dpi=200, bbox_inches="tight"); plt.show()
print("saved:", f"{OUT}/results_passk_hard50.png")

# %% notebook cell 80
import shutil, os, json, time, platform, subprocess
import torch, transformers
OUT = "/kaggle/working/lrm"
info = dict(saved=time.strftime("%Y-%m-%d %H:%M"), python=platform.python_version(),
            torch=torch.__version__, transformers=transformers.__version__)
json.dump(info, open(f"{OUT}/environment.json", "w"), indent=1)
subprocess.run(f"pip freeze > {OUT}/requirements_frozen.txt", shell=True)
for f in sorted(os.listdir(OUT)): print(f)
shutil.make_archive("/kaggle/working/lrm_bundle", "zip", OUT)
from IPython.display import FileLink
FileLink("lrm_bundle.zip")

# %% notebook cell 82
# ---- Bootstrap: rebuilds everything the later cells need in a fresh session ----
import os, re, json, random, torch
from datasets import load_dataset
from transformers import AutoTokenizer

OUT  = "/kaggle/working/lrm"; os.makedirs(OUT, exist_ok=True)
name = "Qwen/Qwen2.5-1.5B-Instruct"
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
test_all = t[:100]

if os.path.exists(f"{OUT}/test_100.json"):
    saved = json.load(open(f"{OUT}/test_100.json"))
    assert {e["question"] for e in saved} == {e["question"] for e in test_all}, "test split differs from the original 100"
if not os.path.exists(f"{OUT}/test_hard50.json"):
    steps = {ex["question"]: ex["answer"].split("####")[0].count("\n") + 1 for ex in gsm["test"]}
    order = sorted(range(100), key=lambda i: -steps[test_all[i]["question"]])
    json.dump([test_all[i] for i in order[:50]], open(f"{OUT}/test_hard50.json", "w"))
    json.dump(test_all, open(f"{OUT}/test_100.json", "w"))

tok = AutoTokenizer.from_pretrained(name, padding_side="left")
PATTERN = re.compile(r"<think>.*?</think>\s*<answer>(.*?)</answer>", re.DOTALL)
def last_number(s):
    n = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(n[-1]) if n else None

assert len(pool) >= 1800
print("pool:", len(pool), "| pad id:", tok.pad_token_id, "| eos id:", tok.eos_token_id, "| GPU:", torch.cuda.is_available())

# %% notebook cell 83
# ---- Item 2a: PURE GRPO from the base model (fresh LoRA, same config / data / seeds as SFT->GRPO). Resumable. ----
import gc, json, os, time, random, torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel

# free whatever is on the GPU from earlier cells
for v in ["model", "opt", "params", "p", "logits", "lp", "logp", "loss", "seq", "gen", "enc", "scaler"]:
    globals().pop(v, None)
gc.collect(); torch.cuda.empty_cache()

PURE = f"{OUT}/lora_pure_grpo"
LOG  = f"{OUT}/train_log_pure_grpo.json"
os.makedirs(PURE, exist_ok=True)
start = json.load(open(f"{PURE}/step.json"))["step"] if os.path.exists(f"{PURE}/step.json") else 0
log = json.load(open(LOG)) if (start and os.path.exists(LOG)) else []
log = [r for r in log if r["step"] <= start]
print("resuming from step", start)

model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
if start:
    model = PeftModel.from_pretrained(model, PURE, is_trainable=True)
else:
    random.seed(0); torch.manual_seed(0)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()      # must say 18,464,768 (same as the other arms)
model.eval()                            # same as the SFT->GRPO loop (LoRA dropout off during RL)

params = [p for p in model.parameters() if p.requires_grad]
for p in params: p.data = p.data.float()
opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda")

STEPS, P, G = 200, 4, 4
train_pool = pool[1000:]
MAX_MIN = 480                           # stop cleanly (at a checkpoint) after this many minutes; re-run the cell to resume

def reward(text, gold):
    m = PATTERN.search(text)
    right = last_number(m.group(1) if m else text) == float(gold)
    return 1.0 * right + 0.1 * bool(m)

t0 = time.time()
for step in range(start, STEPS):
    if step % 25 == 0 and (time.time() - t0) / 60 > MAX_MIN:
        print(f"time budget reached at step {step}: re-run this cell to resume"); break
    torch.manual_seed(step)
    opt.zero_grad()
    rs, fm, lens, ents, used = [], [], [], [], 0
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
        texts = [tok.decode(g, skip_special_tokens=True) for g in gen]
        r = torch.tensor([reward(t, e["gold"]) for t in texts], device="cuda")
        rs += r.tolist(); fm += [bool(PATTERN.search(t)) for t in texts]
        end = (gen == tok.eos_token_id) | (gen == tok.pad_token_id)
        cm = (end.cumsum(1) - end.int()) == 0
        lens += cm.sum(1).tolist()
        if r.max() == r.min():
            continue
        used += 1
        adv = (r - r.mean()) / (r.std() + 1e-4)

        model.config.use_cache = False
        for j in range(G):                      # one sample at a time
            L = int(cm[j].sum())
            ids = seq[j:j+1, :n + L]
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids).logits[:, n - 1:-1]
            lp = logits.float().log_softmax(-1)
            logp = lp.gather(-1, ids[:, n:].unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                d = lp.detach(); ents.append(float(-(d.exp() * d).sum(-1).mean()))   # mean token entropy of the policy
            loss = -adv[j] * logp.mean() / (G * P)
            scaler.scale(loss).backward()
            del logits, lp, logp, loss

    if used:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()

    rec = dict(step=step + 1, reward=sum(rs) / len(rs), acc=sum(x >= 1.0 for x in rs) / len(rs),
               fmt=sum(fm) / len(fm), useful=used, mean_len=sum(lens) / len(lens),
               entropy=(sum(ents) / len(ents)) if ents else None)
    log.append(rec)
    print(f"step {rec['step']}/{STEPS}  reward {rec['reward']:.2f}  acc {rec['acc']:.2f}  fmt {rec['fmt']:.2f}  "
          f"useful {used}/{P}  len {rec['mean_len']:.0f}  ent {rec['entropy'] if rec['entropy'] is None else round(rec['entropy'], 3)}  "
          f"[{(time.time()-t0)/60:.1f} min]")
    if (step + 1) % 25 == 0 or step + 1 == STEPS:
        model.save_pretrained(PURE)
        json.dump({"step": step + 1}, open(f"{PURE}/step.json", "w"))
        json.dump(log, open(LOG, "w"))
print("done. saved:", PURE, LOG)

# %% notebook cell 84
# ---- Save the finished pure-GRPO run right away (a lost session must not undo hours of training) ----
import os, json, zipfile
from IPython.display import FileLink, display
OUT = "/kaggle/working/lrm"
step = json.load(open(f"{OUT}/lora_pure_grpo/step.json"))["step"]
print("checkpoint step:", step)
assert step == 200, "training not finished: re-run the training cell to resume"
zp = "/kaggle/working/pure_grpo_final.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["lora_pure_grpo/adapter_model.safetensors", "lora_pure_grpo/adapter_config.json",
              "lora_pure_grpo/step.json", "train_log_pure_grpo.json"]:
        z.write(f"{OUT}/{f}", f)
print("zip size (MB):", round(os.path.getsize(zp) / 1e6, 1))
display(FileLink("pure_grpo_final.zip"))


# %% notebook cell 88
import os, zipfile
from IPython.display import FileLink
R = "/kaggle/working/lrm"
need = [f"{R}/lora_pure_grpo/adapter_model.safetensors", f"{R}/lora_pure_grpo/adapter_config.json",
        f"{R}/lora_pure_grpo/step.json", f"{R}/train_log_pure_grpo.json"]
for p in need: print("OK     " if os.path.exists(p) else "MISSING", p)
if all(os.path.exists(p) for p in need):
    print("step.json:", open(f"{R}/lora_pure_grpo/step.json").read())     # must say 200
    Z = "/kaggle/working/pure_grpo_artifacts.zip"
    with zipfile.ZipFile(Z, "w", zipfile.ZIP_DEFLATED) as z:
        for p in need + [f"{R}/lora_pure_grpo/README.md"]:
            if os.path.exists(p): z.write(p, os.path.relpath(p, "/kaggle/working"))
    print("zip:", round(os.path.getsize(Z) / 1e6), "MB")
    display(FileLink("pure_grpo_artifacts.zip"))

# %% notebook cell 89
# ---- Check: is the pure-GRPO adapter the finished 200-step one? (no GPU needed) ----
import json, os
OUT = "/kaggle/working/lrm"
p = f"{OUT}/lora_pure_grpo/step.json"
lp = f"{OUT}/train_log_pure_grpo.json"
step = json.load(open(p))["step"] if os.path.exists(p) else None
n_log = len(json.load(open(lp))) if os.path.exists(lp) else 0
print("adapter checkpoint step:", step, "| log entries:", n_log)
if step == 200:
    print("OK -> run the 'Item 2b' sampling cell next.")
else:
    print("NOT finished. To resume: run the setup cells (the one starting 'import os, re, json, random, time, math',",
          "then the one starting 'assert torch.cuda.is_available()'), then the Repair cell, then the Item 2a training cell.",
          "It resumes from step", step, "by itself (about 3.6 GPU hours). Do NOT re-run the restore cell after training.")


# %% notebook cell 90
pass  # notebook command: !ls /kaggle/working/lrm

# %% notebook cell 91
# ---- Item 2b: sample PURE GRPO on hard-50 (identical settings/seeds to the other arms). Resumable. ----
import gc, os, re, json, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

OUT  = "/kaggle/working/lrm"
name = "Qwen/Qwen2.5-1.5B-Instruct"
assert json.load(open(f"{OUT}/lora_pure_grpo/step.json"))["step"] == 200, "pure-GRPO training is not finished"

for v in ["model", "opt", "params", "scaler", "logits", "lp", "logp", "loss", "seq", "gen", "enc"]:
    globals().pop(v, None)
gc.collect(); torch.cuda.empty_cache()

tok = AutoTokenizer.from_pretrained(name, padding_side="left")
test = json.load(open(f"{OUT}/test_hard50.json")); assert len(test) == 50
PATTERN = re.compile(r"<think>.*?</think>\s*<answer>(.*?)</answer>", re.DOTALL)
def last_number(s):
    n = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(n[-1]) if n else None

model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
model = PeftModel.from_pretrained(model, f"{OUT}/lora_pure_grpo")
model.eval(); model.config.use_cache = True

N, TEMP, TOP_P, MAX_NEW, N_PROBLEMS = 64, 0.6, 0.95, 512, 50

def sample(idx):
    e = test[idx]
    text = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}], tokenize=False, add_generation_prompt=True)
    enc = tok([text], return_tensors="pt").to("cuda")
    torch.manual_seed(10_000 + idx)
    with torch.no_grad():
        seq = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP,
                             top_p=TOP_P, num_return_sequences=N, use_cache=True)
    ok, fmt, toks = [], [], []
    for g in seq[:, enc.input_ids.shape[1]:]:
        tx = tok.decode(g, skip_special_tokens=True)
        m = PATTERN.search(tx)
        ok.append(last_number(m.group(1) if m else tx) == float(e["gold"]))
        fmt.append(bool(m)); toks.append(int((g != tok.pad_token_id).sum()))
    return dict(ok=ok, fmt=fmt, tokens=toks)

path = f"{OUT}/samples_pure_grpo.json"
done = json.load(open(path)) if os.path.exists(path) else {}
t0 = time.time()
for idx in range(N_PROBLEMS):
    if str(idx) in done: continue
    done[str(idx)] = sample(idx)
    json.dump(done, open(path, "w"))
    print(f"pure_grpo: {idx+1}/{N_PROBLEMS}  {time.time()-t0:.0f}s")
print("done ->", path)

# %% notebook cell 92
# ---- Item 2c: offline on-policy token entropy for all 4 arms on the hard-50 prompts ----
import gc, os, json, time, torch, numpy as np
from contextlib import nullcontext
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

OUT  = "/kaggle/working/lrm"
name = "Qwen/Qwen2.5-1.5B-Instruct"
for v in ["model", "opt", "params", "scaler", "logits", "lp", "logp", "loss", "seq", "gen", "enc"]:
    globals().pop(v, None)
gc.collect(); torch.cuda.empty_cache()

tok = AutoTokenizer.from_pretrained(name, padding_side="left")
test = json.load(open(f"{OUT}/test_hard50.json"))
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
model = PeftModel.from_pretrained(model, f"{OUT}/lora_grpo", adapter_name="sft_grpo")
model.load_adapter(f"{OUT}/lora_rollout", adapter_name="sft_rollout")
model.load_adapter(f"{OUT}/lora_pure_grpo", adapter_name="pure_grpo")
model.eval(); model.config.use_cache = True

def use(label):
    if label == "base": return model.disable_adapter()
    model.set_adapter(label); return nullcontext()

G, MAX_NEW = 4, 512
res, path = {}, f"{OUT}/results_entropy_hard50.json"
for label in ["base", "sft_rollout", "sft_grpo", "pure_grpo"]:
    per_problem, lens, t0 = [], [], time.time()
    for idx, e in enumerate(test):
        text = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}], tokenize=False, add_generation_prompt=True)
        enc = tok([text], return_tensors="pt").to("cuda"); n = enc.input_ids.shape[1]
        torch.manual_seed(20_000 + idx)
        with use(label):
            model.config.use_cache = True
            with torch.no_grad():
                seq = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=1.0, num_return_sequences=G)
            gen = seq[:, n:]
            end = (gen == tok.eos_token_id) | (gen == tok.pad_token_id)
            cm = (end.cumsum(1) - end.int()) == 0
            ents = []
            for j in range(G):
                L = int(cm[j].sum()); lens.append(L)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    lg = model(input_ids=seq[j:j+1, :n + L]).logits[:, n - 1:-1].float()
                lp = lg.log_softmax(-1)
                ents.append(float(-(lp.exp() * lp).sum(-1).mean()))
                del lg, lp
        per_problem.append(float(np.mean(ents)))
    pp = np.array(per_problem)
    res[label] = dict(mean_entropy=float(pp.mean()), se=float(pp.std(ddof=1) / np.sqrt(len(pp))),
                      mean_len=float(np.mean(lens)), per_problem=per_problem)
    print(f"{label:12s} entropy {pp.mean():.3f} +/- {res[label]['se']:.3f} (SE over 50 problems) | mean len {np.mean(lens):.0f} | {time.time()-t0:.0f}s")
    json.dump(res, open(path, "w"))
print("saved", path)

# %% notebook cell 94
# ---- Pure-GRPO training log (steps 1-200) -> one JSON + curves (no GPU) ----
import os, json, csv, glob, numpy as np, matplotlib.pyplot as plt
OUT = "/kaggle/working/lrm"
log = {r["step"]: r for r in json.load(open(f"{OUT}/train_log_pure_grpo.json"))}
if len(log) < 200:
    hits = (glob.glob("/kaggle/working/**/pure_grpo_log_steps26-200_recovered.csv", recursive=True)
            + glob.glob("/kaggle/input/**/pure_grpo_log_steps26-200_recovered.csv", recursive=True))
    assert hits, "log has <200 steps and the recovered CSV was not found"
    for r in csv.DictReader(open(hits[0])):
        s = int(r["step"])
        if s not in log:
            log[s] = dict(step=s, reward=float(r["reward"]), acc=float(r["acc"]), fmt=float(r["fmt"]),
                          useful=int(r["useful"]), mean_len=float(r["mean_len"]),
                          entropy=None if r["entropy"] in ("", "None") else float(r["entropy"]))
rows = [log[s] for s in sorted(log)]
assert [r["step"] for r in rows] == list(range(1, 201)), "log still has gaps"
json.dump(rows, open(f"{OUT}/train_log_pure_grpo_full.json", "w"))

S = np.arange(1, 201)
R = np.array([r["reward"] for r in rows]); L = np.array([r["mean_len"] for r in rows])
E = np.array([np.nan if r["entropy"] is None else r["entropy"] for r in rows])
U = np.array([r["useful"] for r in rows])
for name, x in [("reward", R), ("entropy", E), ("length", L)]:
    print(f"{name:8s} steps 1-50: {np.nanmean(x[:50]):.3f} | steps 151-200: {np.nanmean(x[150:]):.3f}")
print(f"useful groups/4: {U[:50].mean():.2f} -> {U[150:].mean():.2f}; steps with no signal: {(U == 0).sum()}")

def ma(x, w=20):
    x = np.where(np.isnan(x), np.nanmean(x), x); return np.convolve(x, np.ones(w) / w, mode="valid")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, y, t in zip(ax, (R, E, L), ("mean reward (max 1.1)", "mean token entropy (nats)", "mean completion length")):
    a.plot(S, y, alpha=.3); a.plot(S[19:], ma(y), lw=2); a.set_xlabel("GRPO step"); a.set_title("Pure GRPO: " + t, fontsize=9); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/pure_grpo_training_curves.png", dpi=200); plt.show()


# %% notebook cell 96
# ---- Greedy outputs WITH TEXT on the hard-50 for every arm (input for the CoT error analysis). Resumable. ----
import gc, os, re, json, time, torch
from contextlib import nullcontext
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

OUT  = "/kaggle/working/lrm"
name = "Qwen/Qwen2.5-1.5B-Instruct"
for v in ["model", "opt", "params", "scaler", "logits", "lp", "logp", "loss", "seq", "gen", "enc"]:
    globals().pop(v, None)
gc.collect(); torch.cuda.empty_cache()

PATTERN = re.compile(r"<think>.*?</think>\s*<answer>(.*?)</answer>", re.DOTALL)
def last_number(s):
    n = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(n[-1]) if n else None

tok = AutoTokenizer.from_pretrained(name, padding_side="left")
test = json.load(open(f"{OUT}/test_hard50.json")); assert len(test) == 50
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
model = PeftModel.from_pretrained(model, f"{OUT}/lora_grpo", adapter_name="sft_grpo")
model.load_adapter(f"{OUT}/lora_rollout", adapter_name="sft_rollout")
arms = ["base", "sft_rollout", "sft_grpo"]
ps = f"{OUT}/lora_pure_grpo/step.json"
if os.path.exists(ps) and json.load(open(ps))["step"] == 200:
    model.load_adapter(f"{OUT}/lora_pure_grpo", adapter_name="pure_grpo"); arms.append("pure_grpo")
else:
    print("pure_grpo is not the finished 200-step adapter -> skipped")
model.eval()

def use(label):
    if label == "base": return model.disable_adapter()
    model.set_adapter(label); return nullcontext()

BS = 10
for label in arms:
    path = f"{OUT}/greedy_hard50_{label}.json"
    if os.path.exists(path): print(label, "already saved"); continue
    rows, t0 = [], time.time()
    for i in range(0, len(test), BS):
        batch = test[i:i + BS]
        texts = [tok.apply_chat_template([{"role": "user", "content": e["prompt"]}], tokenize=False,
                 add_generation_prompt=True) for e in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda"); n = enc.input_ids.shape[1]
        with use(label), torch.no_grad():
            out = model.generate(**enc, max_new_tokens=512, do_sample=False, use_cache=True)
        for e, g in zip(batch, out[:, n:]):
            tx = tok.decode(g, skip_special_tokens=True)
            m = PATTERN.search(tx)
            right = last_number(m.group(1) if m else tx) == float(e["gold"])
            rows.append(dict(q=e["question"], gold=e["gold"], text=tx, tokens=int((g != tok.pad_token_id).sum()),
                             fmt=bool(m), strict=bool(m) and right, lenient=right))
    json.dump(rows, open(path, "w"))
    print(f"{label:12s} strict {sum(r['strict'] for r in rows)}/50  format {sum(r['fmt'] for r in rows)}/50  [{time.time()-t0:.0f}s]")


# %% notebook cell 97
# ---- CoT error analysis on the hard-50 (greedy outputs). Reads saved files only; no GPU. ----
import os, json, csv, random
from collections import Counter
OUT = "/kaggle/working/lrm"
arms = [a for a in ["base", "sft_rollout", "sft_grpo", "pure_grpo"] if os.path.exists(f"{OUT}/greedy_hard50_{a}.json")]
R = {a: {r["q"]: r for r in json.load(open(f"{OUT}/greedy_hard50_{a}.json"))} for a in arms}
qs = list(R["base"])

def category(r):
    if r["strict"]: return "correct"
    if r["lenient"]: return "right number, format violated"
    if not r["fmt"] and r["tokens"] >= 510: return "truncated at token cap, no answer"
    if not r["fmt"]: return "no <answer> tag"
    return "wrong answer (label by hand)"

for a in arms:
    c = Counter(category(R[a][q]) for q in qs)
    print(f"\n{a}:  " + " | ".join(f"{k}: {v}" for k, v in c.most_common()))

random.seed(0)
for x, y in [("base", "sft_grpo"), ("base", "pure_grpo"), ("sft_grpo", "pure_grpo")]:
    if x in arms and y in arms:
        lost = [q for q in qs if R[x][q]["strict"] and not R[y][q]["strict"]]
        won  = [q for q in qs if R[y][q]["strict"] and not R[x][q]["strict"]]
        print(f"\n=== {y} vs {x}: lost {len(lost)}, won {len(won)} (hard-50 greedy; small counts, use for examples, not tests) ===")
        for title, grp in (("LOST", lost), ("WON", won)):
            for q in random.sample(grp, min(2, len(grp))):
                print(f"\n[{title}] Q: {q[:220]}\nGOLD: {R[x][q]['gold']}\n  {x}: {R[x][q]['text'][:420]!r}\n  {y}: {R[y][q]['text'][:420]!r}")

with open(f"{OUT}/error_analysis_to_label.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["arm", "category", "question", "gold", "model_text", "my_label"])
    for a in arms:
        bad = [q for q in qs if not R[a][q]["strict"]]
        for q in bad[:25]:
            w.writerow([a, category(R[a][q]), q, R[a][q]["gold"], R[a][q]["text"], ""])
print("\nsaved", f"{OUT}/error_analysis_to_label.csv", "-> fill my_label (arithmetic slip / wrong setup / misread / missing step / truncation / format)")


# %% notebook cell 99
# ---- VIVA DEMO: one hard-50 question through every arm, side by side (run after the greedy-outputs cell) ----
assert "model" in globals() and "use" in globals(), "run the greedy-outputs cell first (it loads the model and adapters)"
def demo(idx, show=600):
    e = test[idx]
    text = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}], tokenize=False, add_generation_prompt=True)
    enc = tok([text], return_tensors="pt").to("cuda"); n = enc.input_ids.shape[1]
    print("QUESTION:", e["question"], "\nGOLD:", e["gold"])
    for label in arms:
        with use(label), torch.no_grad():
            out = model.generate(**enc, max_new_tokens=512, do_sample=False, use_cache=True)
        tx = tok.decode(out[0, n:], skip_special_tokens=True)
        m = PATTERN.search(tx)
        ok = m is not None and last_number(m.group(1)) == float(e["gold"])
        print(f"\n--- {label} | format {'OK' if m else 'MISSING'} | {'CORRECT' if ok else 'WRONG'} | {out.shape[1]-n} tokens ---\n{tx[:show]}")
for i in (0, 7, 21):
    demo(i); print("\n" + "=" * 90)


# %% notebook cell 101
# ---- Comparison: 3.2 (official harness) vs 3.3 (my pipeline). Loads saved files only; no GPU. ----
import json, glob
import matplotlib.pyplot as plt
from math import comb

SAVE_DIR = "/kaggle/working/rlvr_repro"
OUT = "/kaggle/working/lrm"

def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)

files32 = sorted(glob.glob(f"{SAVE_DIR}/*_summary.json"))
assert files32, f"no 3.2 summary json in {SAVE_DIR}"
S32 = json.load(open(files32[-1]))
S33 = json.load(open(f"{OUT}/results_passk_hard50.json"))

# 1) estimator cross-check: recompute 3.2's curve from its per-problem correct counts with MY estimator
n32 = S32["n_sampling"]
KS32 = sorted(int(k) for k in S32["pass_at_k"])
mine = {k: sum(pass_at_k(n32, c, k) for c in S32["per_problem_correct"]) / len(S32["per_problem_correct"]) for k in KS32}
diff = max(abs(mine[k] - S32["pass_at_k"][str(k)]) for k in KS32)
print(f"estimator cross-check: max |mine - official| over k={KS32}: {diff:.2e}")
assert diff < 1e-9, "estimators disagree"

# 2) side-by-side table (k <= 16, the range both runs share)
KS = [k for k in (1, 2, 4, 8, 16) if k in KS32]
rows = [("3.2 base, official harness", S32["n_problems"], n32, {k: S32["pass_at_k"][str(k)] for k in KS})]
for m, c in S33["curve"].items():
    rows.append((f"3.3 {m}, my pipeline", S33["n_problems"], S33["N"], {k: c[str(k)] for k in KS}))
print(f"\n{'run':32s} {'probs':>5s} {'n':>3s}  " + "  ".join(f"pass@{k:<2d}" for k in KS))
for name, npb, n, cv in rows:
    print(f"{name:32s} {npb:5d} {n:3d}  " + "  ".join(f"{cv[k]:7.3f}" for k in KS))

# 3) overlay of the curves
for name, _, _, cv in rows:
    plt.plot(KS, [cv[k] for k in KS], marker="o", linestyle="--" if name.startswith("3.2") else "-", label=name)
plt.xscale("log", base=2); plt.xticks(KS, KS); plt.xlabel("k"); plt.ylabel("pass@k")
plt.title("pass@k, k<=16 (different prompts and problem sets)"); plt.legend(fontsize=7); plt.grid(alpha=.3)
plt.savefig(f"{OUT}/compare_3_2_vs_3_3.png", dpi=200, bbox_inches="tight"); plt.show()
print("\nNOTE: absolute levels differ because the problem sets and prompts differ. Compare curve SHAPE and the estimator, not levels.")

# %% notebook cell 106
import glob, shutil
L = "/kaggle/working/lrm"
for n in ["base_500", "sft_500", "grpo_500", "sft_grpo_100"]:
    hits = glob.glob(f"/kaggle/input/**/{n}_results*.json", recursive=True)
    assert hits, f"{n}_results.json is not attached"
    shutil.copy(hits[0], f"{L}/{n}_results.json")
    print("copied", n)

# %% notebook cell 107
# ---- Verify the Phase-2 result files against the Phase 2.3 table (CPU only) ----
import json, glob, os
L = "/kaggle/working/lrm"
expect = {   # file: (n, strict %, lenient %, format %, avg tokens)  from phase2_3_ablation_table.md
    "base_512_results.json":     (100, 55.0, 59.0, 92.0, 179.3),
    "rollout_sft_results.json":  (100, 59.0, 59.0, 98.0, 200.2),
    "sft_grpo_100_results.json": (100, 62.0, 62.0, 98.0, 207.7),
    "base_500_results.json":     (500, 55.8, 60.8, 89.2, 182.7),
    "sft_500_results.json":      (500, 58.2, 58.2, 99.0, 190.8),
    "grpo_500_results.json":     (500, 65.6, 65.6, 99.0, 201.4),
}
for name, (n, st, le, fm, tk) in expect.items():
    p = f"{L}/{name}"
    if not os.path.exists(p): print(f"MISSING  {name}"); continue
    r = json.load(open(p)); m = len(r)
    got = (m, 100*sum(x["strict"] for x in r)/m, 100*sum(x["lenient"] for x in r)/m, 100*sum(x["fmt"] for x in r)/m, sum(x["tokens"] for x in r)/m)
    ok = got[0] == n and all(abs(g - e) < 0.15 for g, e in zip(got[1:4], (st, le, fm))) and abs(got[4] - tk) < 0.15
    print(("MATCH    " if ok else "DIFFERS  ") + f"{name:27s} n={got[0]} strict {got[1]:.1f} lenient {got[2]:.1f} format {got[3]:.1f} tokens {got[4]:.1f}   (table: {n}, {st}, {le}, {fm}, {tk})")
print("\nother *results*.json files in lrm:", sorted(os.path.basename(f) for f in glob.glob(f"{L}/*results*.json") if os.path.basename(f) not in expect))

# %% notebook cell 108
# ---- Hypothesis test (Track A): does SFT before GRPO shrink dSE without collapsing pass@64, compared with pure GRPO? ----
# CPU only. Reads the saved samples/entropy files and writes lrm/hypothesis_test.txt (the packaging cell picks it up).
import json, os, numpy as np
from math import comb

OUT, N = "/kaggle/working/lrm", 64
ARMS = ["base", "sft_rollout", "sft_grpo", "pure_grpo"]
for a in ARMS: assert os.path.exists(f"{OUT}/samples_{a}.json"), f"missing samples_{a}.json"

def pass_at_k(n, c, k): return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)
D = {a: json.load(open(f"{OUT}/samples_{a}.json")) for a in ARMS}
ids = sorted(D["base"], key=int)
assert all(sorted(D[a], key=int) == ids for a in ARMS), "arms cover different problems"
C = {a: np.array([sum(D[a][i]["ok"]) for i in ids]) for a in ARMS}
P = lambda a, k: np.array([pass_at_k(N, c, k) for c in C[a]])        # per-problem pass@k

rng = np.random.default_rng(0)
IDX = rng.integers(0, len(ids), (4000, len(ids)))                    # bootstrap over problems
def boot(v):
    m = v[IDX].mean(1); return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
pc = lambda t: f"{100*t[0]:5.1f} [{100*t[1]:5.1f}, {100*t[2]:5.1f}]"
pd = lambda t: f"{100*t[0]:+5.1f} [{100*t[1]:+5.1f}, {100*t[2]:+5.1f}]"

lines = []
def say(s=""): print(s); lines.append(s)

say("HYPOTHESIS TEST (hard-50, N=64 samples per problem, T=0.6). Percent; brackets = 95% bootstrap CI over problems.")
say(f"{'arm':12s} {'pass@1':>22s} {'pass@64':>22s} {'dSE(64)':>22s}  solved@64")
base64 = P("base", 64)
for a in ARMS:
    say(f"{a:12s} {pc(boot(P(a, 1))):>22s} {pc(boot(P(a, 64))):>22s} {pc(boot(base64 - P(a, 1))):>22s}  {(C[a] > 0).sum()}/{len(ids)}")
say("(dSE(64) = base pass@64 - model pass@1; smaller = the tuned model's single try is closer to base's best-of-64)")

say("\nPaired differences, pure_grpo minus sft_grpo (percentage points):")
for k in (1, 4, 16, 64): say(f"  pass@{k:<2d} {pd(boot(P('pure_grpo', k) - P('sft_grpo', k)))}")
say(f"  dSE(64) {pd(boot((base64 - P('pure_grpo', 1)) - (base64 - P('sft_grpo', 1))))}   (negative = pure GRPO has the smaller gap)")

say("\nCoverage vs base (problems solved at least once in 64 tries):")
solved = {a: {int(i) for i, c in zip(ids, C[a]) if c > 0} for a in ARMS}
for a in ARMS[1:]: say(f"  {a:12s} lost {sorted(solved['base'] - solved[a])}  gained {sorted(solved[a] - solved['base'])}")

ent = json.load(open(f"{OUT}/results_entropy_hard50.json")) if os.path.exists(f"{OUT}/results_entropy_hard50.json") else {}
if ent:
    say("\nMean token entropy on the model's own samples (nats; lower = more peaked / less diverse):")
    for a in ARMS:
        if a in ent: say(f"  {a:12s} {ent[a]['mean_entropy']:.3f} +/- {ent[a]['se']:.3f} (SE)   change vs base {100*(ent[a]['mean_entropy']/ent['base']['mean_entropy']-1):+.0f}%")

d_sft = (base64 - P("sft_grpo", 1)).mean(); d_pure = (base64 - P("pure_grpo", 1)).mean()
p_sft, p_pure = P("sft_grpo", 64).mean(), P("pure_grpo", 64).mean()
ok = (d_sft < d_pure) and (p_sft >= p_pure)
say("\nDECISION RULE: the hypothesis is SUPPORTED if SFT->GRPO has a smaller dSE(64) than pure GRPO AND a pass@64 at least as high.")
say(f"  SFT->GRPO: dSE {100*d_sft:.1f}, pass@64 {100*p_sft:.1f}   |   pure GRPO: dSE {100*d_pure:.1f}, pass@64 {100*p_pure:.1f}")
say("  VERDICT: " + ("SUPPORTED" if ok else "NOT SUPPORTED") + " on this data (50 problems, one seed; read the CIs above before claiming more).")
open(f"{OUT}/hypothesis_test.txt", "w").write("\n".join(lines) + "\n")
print("\nsaved", f"{OUT}/hypothesis_test.txt")
