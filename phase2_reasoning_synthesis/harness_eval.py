# Run base, SFT->GRPO and pure GRPO through the OFFICIAL limit-of-RLVR math_eval.py on the hard-50.
# Needs: T4 GPU, internet, and the merged_sft_grpo / merged_pure_grpo folders from the merge cell.
# Safe to re-run: finished chunks are skipped.
import os, sys, json, glob, subprocess
from pathlib import Path

SMOKE = False          # first run: 5 problems x 4 samples. Then set to False for the real run.

W = Path("/kaggle/working")
OFF, MINE = W / "official_hard50", W / "my_repo"
EVAL = OFF / "math/examples/math_eval"
OUT = W / ("harness_smoke" if SMOKE else "harness_hard50")
N_PROBLEMS, N_SAMPLING, CHUNK = (5, 4, 5) if SMOKE else (50, 64, 5)
INSTR = "\nThink step by step inside <think></think>, then give only the final number inside <answer></answer>."
MODELS = {"base": "Qwen/Qwen2.5-1.5B-Instruct",
          "sft_grpo": str(W / "merged_sft_grpo"),
          "pure_grpo": str(W / "merged_pure_grpo")}

def sh(cmd, cwd=None):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    assert p.wait() == 0, f"command failed: {cmd}"

for arm in ("sft_grpo", "pure_grpo"):
    assert (Path(MODELS[arm]) / "config.json").exists(), f"run the merge cell first ({arm} is missing)"

# 1. fresh official code at the same commit, plus your existing patches
if not MINE.exists():
    sh(f"git clone -q https://github.com/Maria-Gul28/Gen-AI-Term-Project.git {MINE}")
if not OFF.exists():
    sh(f"git clone -q https://github.com/LeapLabTHU/limit-of-RLVR.git {OFF}")
    sh("git checkout -q 79c348f", cwd=OFF)
    sh(f"git apply {MINE}/phase2_reasoning_synthesis/rlvr_repro/limit_of_rlvr_patches.diff", cwd=OFF)

# upstream deletes the model folder after loading: never run without the patch
code = (EVAL / "math_eval.py").read_text()
assert 'os.system(f"rm -rf' not in code, "rm -rf is still active, stop"

# 2. NEW modification: think-answer prompt and grading (same as your own pipeline)
def patch(path, old, new):
    s = path.read_text()
    if new in s:
        return
    assert old in s, f"patch anchor not found in {path.name}: {old!r}"
    path.write_text(s.replace(old, new, 1))

template = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{input}" + INSTR + "<|im_end|>\n<|im_start|>assistant\n")
patch(EVAL / "utils.py", '    "qwen-boxed": (',
      f'    "think-answer": ({template!r}, "{{output}}", "\\n\\n"),\n    "qwen-boxed": (')

patch(EVAL / "parser.py", "def run_execute(",
      '''def extract_think_answer(text):
    import re
    m = re.search(r"<think>.*?</think>\\s*<answer>(.*?)</answer>", text, re.DOTALL)
    nums = re.findall(r"-?\\d+(?:\\.\\d+)?", (m.group(1) if m else text).replace(",", ""))
    if not nums:
        return ""
    x = float(nums[-1])
    return str(int(x)) if x.is_integer() else str(x)


def run_execute(''')
patch(EVAL / "parser.py", '    if "program_only" in prompt_type:',
      '    if prompt_type == "think-answer":\n        prediction = extract_think_answer(result)\n'
      '    elif "program_only" in prompt_type:')

# 3. your hard-50 as a dataset the harness can read
(EVAL / "data/hard50").mkdir(parents=True, exist_ok=True)
items = json.load(open(MINE / "phase2_reasoning_synthesis/test_hard50.json"))
with open(EVAL / "data/hard50/test.jsonl", "w") as f:
    for i, e in enumerate(items):
        f.write(json.dumps({"idx": i, "question": e["question"], "gt_cot": "", "gt": e["gold"]}) + "\n")

# 4. dependencies
sh(f"{sys.executable} -m pip uninstall -y -q torchao latex2sympy2")
sh(f"{sys.executable} -m pip install -q -e . --use-pep517 --no-deps", cwd=EVAL / "latex2sympy")
sh(f'{sys.executable} -m pip install -q Pebble timeout-decorator jieba regex word2number '
   f'"antlr4-python3-runtime==4.11.1" tqdm pandas packaging accelerate')

# 5. the prompt must match what the models were trained on
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODELS["base"])
want = tok.apply_chat_template([{"role": "user", "content": "Q?" + INSTR}], tokenize=False, add_generation_prompt=True)
assert template.format(input="Q?") == want, "prompt differs from the training chat template"

# 6. run the official evaluation, in chunks
for arm, model in MODELS.items():
    for start in range(0, N_PROBLEMS, CHUNK):
        sh(f"EVAL_DTYPE=float16 CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false {sys.executable} -u math_eval.py "
           f"--model_name_or_path {model} --use_safetensors --data_names hard50 --output_dir {OUT}/{arm} "
           f"--split test --prompt_type think-answer --num_test_sample {N_PROBLEMS} --max_tokens_per_call 512 "
           f"--seed 1 --temperature 0.6 --top_p 0.95 --n_sampling {N_SAMPLING} "
           f"--start {start} --end {min(start + CHUNK, N_PROBLEMS)} --save_outputs", cwd=EVAL)

# 7. pass@k (same formula as the repo's estimator; computed here to avoid importing its modules into the notebook)
from math import comb
ks = [k for k in (1, 4, 16, 64) if k <= N_SAMPLING]
summary = {}
for arm in MODELS:
    rows = {}
    for f in glob.glob(f"{OUT}/{arm}/hard50/*.jsonl"):
        for line in open(f):
            r = json.loads(line); rows[r["idx"]] = r
    assert len(rows) == N_PROBLEMS, f"{arm}: {len(rows)} of {N_PROBLEMS} problems"
    correct = [sum(map(bool, r["score"])) for r in rows.values()]
    res = {f"pass@{k}": round(100 * sum(1 - comb(N_SAMPLING - c, k) / comb(N_SAMPLING, k) for c in correct) / len(correct), 1)
           for k in ks}
    res["solved"] = sum(c > 0 for c in correct)
    summary[arm] = res

top = f"pass@{ks[-1]}"
for arm, res in summary.items():
    res["dSE"] = round(summary["base"][top] - res["pass@1"], 1)
    print(arm, res)
    r = json.loads(open(glob.glob(f"{OUT}/{arm}/hard50/*.jsonl")[0]).readline())
    print("   sample:", repr(r["code"][0][:200]), "| pred:", r["pred"][0], "| gold:", r["gt"])
json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
(OUT / "harness_think_answer.diff").write_text(
    subprocess.run("git diff", shell=True, cwd=OFF, capture_output=True, text=True).stdout)
print("saved in", OUT)