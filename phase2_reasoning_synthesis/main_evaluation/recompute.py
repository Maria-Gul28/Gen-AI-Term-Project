"""Recompute the main-test numbers from the saved answers. No GPU needed (numpy, scipy)."""
import json, os, re
from math import comb
import numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ["base", "sft", "sft_grpo", "pure_grpo", "trl_grpo"]
PATTERN = re.compile(r"<think>.*?</think>\s*<answer>(.*?)</answer>", re.DOTALL)

def load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)

def last_number(s):
    s = re.sub(r"\b(\d{1,2}):([0-5]\d)(?!\d)", lambda m: str(int(m[1]) + int(m[2]) / 60), s.replace(",", ""))
    n = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(n[-1]) if n else None

def grade(text, gold):
    m = PATTERN.search(text)
    return last_number(m.group(1) if m else text) == float(gold), bool(m)

print("500 PROBLEMS   lenient%  format%  strict%  tokens")
right = {}
for a in ARMS:
    rows = load(f"greedy500_{a}.json")
    g = np.array([grade(r["text"], r["gold"]) for r in rows])
    right[a] = {"lenient": g[:, 0], "strict": g[:, 0] & g[:, 1]}
    print(f"{a:12s} {100*g[:, 0].mean():9.1f} {100*g[:, 1].mean():8.1f} {100*right[a]['strict'].mean():8.1f} "
          f"{np.mean([r['tokens'] for r in rows]):8.1f}")

print("\nPAIRED TESTS (exact binomial)")
for b, a in [("base", "sft"), ("base", "sft_grpo"), ("base", "pure_grpo"), ("base", "trl_grpo"),
             ("sft", "sft_grpo"), ("sft", "trl_grpo"), ("sft_grpo", "pure_grpo"), ("sft_grpo", "trl_grpo")]:
    for kind in ("strict", "lenient"):
        won = int((right[a][kind] & ~right[b][kind]).sum()); lost = int((~right[a][kind] & right[b][kind]).sum())
        print(f"{a:9s} vs {b:9s} {kind:8s} +{won} -{lost}  p = {binomtest(won, won + lost).pvalue:.2g}")

idx = np.random.default_rng(0).integers(0, 50, (10000, 50))
def ci(v):
    m = 100 * v[idx].mean(1)
    return f"{100*v.mean():5.1f} [{np.percentile(m, 2.5):.1f}, {np.percentile(m, 97.5):.1f}]"

count = {}
for a in ARMS:
    d = load(f"passk_{a}.json")
    count[a] = [sum(grade(t, d[str(i)]["gold"])[0] for t in d[str(i)]["text"]) for i in range(50)]
pk = lambda a, k: np.array([1 - comb(64 - c, k) / comb(64, k) for c in count[a]])

print("\nHARD-50 pass@k, 95% bootstrap intervals over problems")
for a in ARMS:
    print(f"{a:10s} " + "  ".join(f"@{k} {ci(pk(a, k))}" for k in (1, 4, 16, 64)) + f"  solved {sum(c > 0 for c in count[a])}/50")
print("\nGAIN OVER BASE")
for a in ARMS[1:]:
    print(f"{a:10s} " + "  ".join(f"@{k} {ci(pk(a, k) - pk('base', k))}" for k in (1, 16, 64)))
print("\nSFT->GRPO minus pure GRPO: " + "  ".join(f"@{k} {ci(pk('sft_grpo', k) - pk('pure_grpo', k))}" for k in (1, 64)))

e = {a: np.array(v["per_problem"]) for a, v in load("entropy.json").items()}
print("\nENTROPY")
for a in ARMS:
    print(f"{a:10s} {e[a].mean():.3f}  ({100*(e[a].mean()/e['base'].mean() - 1):+.0f}%)")
