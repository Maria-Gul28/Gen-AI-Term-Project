# %% notebook cell 2
import torch
print(torch.cuda.is_available())

# %% notebook cell 3
import torch, math

def attention(q, k, v, mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))  # how well each question matches each label
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))  # hide anything the mask blocks
    weights = torch.softmax(scores, dim=-1)                    # scores -> percentages that sum to 1
    return weights @ v, weights                                # blend the contents

q = k = v = torch.randn(1, 2, 5, 8)    # 1 sentence, 2 heads, 5 words, 8 numbers per word
mask = torch.tril(torch.ones(5, 5))    # word 3 can't see words 4 and 5
out, w = attention(q, k, v, mask)
print(w[0, 0])

# %% notebook cell 4
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.h = n_heads                 # number of heads
        self.d = d_model // n_heads      # size of each head
        self.wq = nn.Linear(d_model, d_model)  # learned layers that make q, k, v
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)  # mixes the heads back together

    def forward(self, x_q, x_kv, mask=None):
        B, Tq, _ = x_q.shape
        Tk = x_kv.shape[1]
        # make q, k, v, then split each into heads
        q = self.wq(x_q).view(B, Tq, self.h, self.d).transpose(1, 2)
        k = self.wk(x_kv).view(B, Tk, self.h, self.d).transpose(1, 2)
        v = self.wv(x_kv).view(B, Tk, self.h, self.d).transpose(1, 2)
        out, w = attention(q, k, v, mask)               # your function from before
        out = out.transpose(1, 2).reshape(B, Tq, -1)    # glue the heads back together
        return self.wo(out)

x = torch.randn(2, 5, 128)   # 2 sentences, 5 words, 128 numbers per word
mha = MultiHeadAttention(128, 4)
print(mha(x, x, torch.tril(torch.ones(5, 5))).shape)

# %% notebook cell 5
MAX_SEQ_LEN = 128   # handout: 128–256
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)                       # positions 0,1,2,...
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)                             # even slots: sine waves
        pe[:, 1::2] = torch.cos(pos * div)                             # odd slots: cosine waves
        self.register_buffer("pe", pe)                                 # saved, but not learned
    def forward(self, x):
        return x + self.pe[: x.size(1)]                                # add position info to each word

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    def forward(self, x, mask=None):
        x = self.norm1(x + self.attn(x, x, mask))   # attention, add the original back, normalize
        x = self.norm2(x + self.ff(x))              # feed-forward, add the original back, normalize
        return x

x = torch.randn(2, 5, 128)
x = PositionalEncoding(128)(x)
block = TransformerBlock(128, 4, 512)
print(block(x, torch.tril(torch.ones(5, 5))).shape)



# %% notebook cell 6
import os; os.makedirs("/kaggle/working/phase1", exist_ok=True)
import random
import matplotlib.pyplot as plt
random.seed(0); torch.manual_seed(0)

# 1. Dataset: 3 categories made from sentence templates
math_t = ["what is {a} plus {b}", "compute {a} times {b}", "solve for x if x plus {a} equals {b}",
          "find the sum of {a} and {b}", "what is {a} minus {b}", "divide {a} by {b}",
          "what is {a} percent of {b}", "if a train goes {a} miles in {b} hours what is its speed"]
code_t = ["write a python function to reverse a list", "fix the bug in this {a} line loop",
          "write a function that sorts {a} numbers", "what does this python code print",
          "how do i read a file in python", "write a loop that prints numbers up to {a}",
          "explain what this recursive function returns", "why does my code throw an index error on line {a}"]
logic_t = ["if all cats are animals and tom is a cat is tom an animal",
           "all birds fly and a penguin is a bird does it fly",
           "if it rains the ground is wet the ground is dry did it rain",
           "three people sit in a row who sits in the middle",
           "tom is taller than sam and sam is taller than joe who is shortest",
           "either the light is on or off it is not on what is it",
           "if p implies q and p is true what about q",
           "a is not b and b is not c is a equal to c"]

def make(templates, label, n):
    return [(random.choice(templates).format(a=random.randint(2, 99), b=random.randint(2, 99)), label)
            for _ in range(n)]
data = make(math_t, 0, 300) + make(code_t, 1, 300) + make(logic_t, 2, 300)
random.shuffle(data)
train, test = data[:720], data[720:]
names = ["Math", "Code", "Logic"]

# 2. Words -> numbers (0 is reserved for padding)
words = sorted({w for s, _ in data for w in s.split()})
vocab = {"<pad>": 0, **{w: i + 1 for i, w in enumerate(words)}}
MAXLEN = MAX_SEQ_LEN
def encode(s):
    ids = [vocab.get(w, 0) for w in s.split()][:MAXLEN]
    return ids + [0] * (MAXLEN - len(ids))

dev = "cuda"
Xtr = torch.tensor([encode(s) for s, _ in train]).to(dev); ytr = torch.tensor([l for _, l in train]).to(dev)
Xte = torch.tensor([encode(s) for s, _ in test]).to(dev);  yte = torch.tensor([l for _, l in test]).to(dev)

# 3-5. The model
class EncoderClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, d_ff=256, n_layers=2, n_classes=3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = PositionalEncoding(d_model, MAX_SEQ_LEN)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, n_classes)
    def forward(self, ids):
        real = (ids != 0)                          # (B, T): True for real words, False for padding
        mask = real[:, None, None, :]              # (B, 1, 1, T): lets attention skip the padding
        x = self.pos(self.emb(ids) * math.sqrt(self.emb.embedding_dim))
        for layer in self.layers:
            x = layer(x, mask)
        m = real.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1)         # average over real words only
        return self.head(pooled)                   # (B, 3) scores

# 6. Train
model = EncoderClassifier(len(vocab)).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
lossf = nn.CrossEntropyLoss()
losses = []
for epoch in range(15):
    perm = torch.randperm(len(Xtr), device=dev)
    for i in range(0, len(Xtr), 32):
        idx = perm[i:i + 32]
        loss = lossf(model(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())

model.eval()
with torch.no_grad():
    acc = (model(Xte).argmax(1) == yte).float().mean().item()
print("test accuracy:", round(acc, 3))

plt.plot(losses); plt.xlabel("training step"); plt.ylabel("loss"); plt.title("Encoder loss curve"); plt.savefig("/kaggle/working/phase1/encoder_loss.png", dpi=200); plt.show()

# Sanity checks (the handout asks for 3 per model)
for s in ["what is 12 times 7", "write a python function that prints hello", "if p implies q and p is true what about q"]:
    with torch.no_grad():
        print(s, "->", names[model(torch.tensor([encode(s)]).to(dev)).argmax().item()])

# %% notebook cell 7
def enc_len(s, n):
    ids = [vocab.get(w, 0) for w in s.split()][:n]
    return torch.tensor([ids + [0] * (n - len(ids))]).to(dev)
s = "what is 12 times 7"
with torch.no_grad():
    a, b = model(enc_len(s, 16)), model(enc_len(s, 100))
print("padding mask works (same logits at 16 vs 100 pad length):", torch.allclose(a, b, atol=1e-5))

# %% notebook cell 8
# 1. Training text: worked solutions for plus and times
def trace(a, b, op):
    if op == "plus":
        c = a + b
        return f"question : what is {a} plus {b} ? step 1 : add {a} and {b} . step 2 : the sum is {c} . answer : {c} <eos>"
    c = a * b
    return f"question : what is {a} times {b} ? step 1 : multiply {a} and {b} . step 2 : the product is {c} . answer : {c} <eos>"

# 2. Hold 16 questions back for testing
pairs = [(a, b, op) for op in ["plus", "times"] for a in range(1, 10) for b in range(1, 10)]
random.shuffle(pairs)
held, trainp = pairs[:16], pairs[16:]
train_texts = [trace(*p) for p in trainp]

words2 = sorted({w for p in pairs for w in trace(*p).split()})
vocab2 = {"<pad>": 0, **{w: i + 1 for i, w in enumerate(words2)}}
inv2 = {i: w for w, i in vocab2.items()}
L = MAX_SEQ_LEN
def enc2(t):
    ids = [vocab2[w] for w in t.split()]
    return ids + [0] * (L - len(ids))
T = torch.tensor([enc2(t) for t in train_texts]).to(dev)
inp, tgt = T[:, :-1], T[:, 1:]          # 3. input = all but last word, target = all but first word

# 4. The model: same blocks as before, but with a causal mask
class DecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, d_ff=256, n_layers=3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = PositionalEncoding(d_model, MAX_SEQ_LEN)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab_size)
    def forward(self, ids):
        n = ids.size(1)
        mask = torch.tril(torch.ones(n, n, device=ids.device))   # causal mask: no peeking ahead
        x = self.pos(self.emb(ids) * math.sqrt(self.emb.embedding_dim))
        for layer in self.layers:
            x = layer(x, mask)
        return self.head(x)                                       # (B, T, vocab): a score for every possible next word

lm = DecoderLM(len(vocab2)).to(dev)
opt = torch.optim.AdamW(lm.parameters(), lr=1e-3)
lossf = nn.CrossEntropyLoss(ignore_index=0)       # ignore the padding
losses2 = []
for epoch in range(150):
    perm = torch.randperm(len(inp), device=dev)
    for i in range(0, len(inp), 32):
        idx = perm[i:i + 32]
        logits = lm(inp[idx])
        loss = lossf(logits.reshape(-1, logits.size(-1)), tgt[idx].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses2.append(loss.item())

plt.plot(losses2); plt.xlabel("training step"); plt.ylabel("loss"); plt.title("Decoder loss curve"); plt.savefig("/kaggle/working/phase1/decoder_loss.png", dpi=200); plt.show()

# 5. Mask test: change later words, earlier outputs must not move
lm.eval()
a = torch.randint(1, len(vocab2), (1, 10)).to(dev)
b = a.clone(); b[0, 6:] = torch.randint(1, len(vocab2), (4,)).to(dev)
with torch.no_grad():
    print("causal mask works:", torch.allclose(lm(a)[:, :6], lm(b)[:, :6], atol=1e-5))

# 6. Generate from the held-out questions
def generate(prompt, max_new=40):
    ids = [vocab2[w] for w in prompt.split()]
    for _ in range(max_new):
        with torch.no_grad():
            nxt = lm(torch.tensor([ids]).to(dev))[0, -1].argmax().item()
        ids.append(nxt)
        if inv2[nxt] == "<eos>": break
    return " ".join(inv2[i] for i in ids)

right = 0
for a_, b_, op in held:
    expected = trace(a_, b_, op)
    prompt = " ".join(expected.split()[:8])      # just the question part
    out = generate(prompt)
    right += (out == expected)
print("held-out exact matches:", right, "/", len(held))
for a_, b_, op in held[:3]:
    print(generate(" ".join(trace(a_, b_, op).split()[:8])))

# %% notebook cell 9
for a_, b_, op in held:
    expected = trace(a_, b_, op)
    out = generate(" ".join(expected.split()[:8]))
    if out != expected:
        print("EXPECTED:", expected); print("GOT:     ", out); print()

# %% notebook cell 10
# 1. Data: long trace -> short answer
def make_pair(a, b, op):
    long_text = trace(a, b, op).replace(" <eos>", "")
    c = a + b if op == "plus" else a * b
    sym = "+" if op == "plus" else "x"
    short = f"<bos> {a} {sym} {b} = {c} <eos>"
    return long_text, short

words3 = set()
for a_, b_, op in pairs:
    s, t = make_pair(a_, b_, op)
    words3 |= set(s.split()) | set(t.split())
vocab3 = {"<pad>": 0, **{w: i + 1 for i, w in enumerate(sorted(words3))}}
inv3 = {i: w for w, i in vocab3.items()}
LS, LT = MAX_SEQ_LEN, 9
def pad(ids, n): return ids + [0] * (n - len(ids))
def enc_src(s): return pad([vocab3[w] for w in s.split()], LS)
def enc_tgt(t): return pad([vocab3[w] for w in t.split()], LT)

S = torch.tensor([enc_src(make_pair(*p)[0]) for p in trainp]).to(dev)
Tg = torch.tensor([enc_tgt(make_pair(*p)[1]) for p in trainp]).to(dev)
dec_in, dec_out = Tg[:, :-1], Tg[:, 1:]       # teacher forcing: shift by one

# 2-3. Model
class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
    def forward(self, x, enc_out, self_mask, cross_mask):
        x = self.n1(x + self.self_attn(x, x, self_mask))             # looks at its own earlier words
        x = self.n2(x + self.cross_attn(x, enc_out, cross_mask))     # looks across at the encoder's output
        return self.n3(x + self.ff(x))

class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, d_ff=256, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = PositionalEncoding(d_model, MAX_SEQ_LEN)
        self.enc_layers = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.dec_layers = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab_size)
        self.scale = math.sqrt(d_model)
    def encode(self, src):
        src_mask = (src != 0)[:, None, None, :]                       # (B,1,1,Ts): ignore padding
        x = self.pos(self.emb(src) * self.scale)
        for layer in self.enc_layers: x = layer(x, src_mask)
        return x, src_mask
    def decode(self, tgt_in, enc_out, src_mask):
        n = tgt_in.size(1)
        causal = torch.tril(torch.ones(n, n, device=tgt_in.device))   # no peeking at future answer words
        x = self.pos(self.emb(tgt_in) * self.scale)
        for layer in self.dec_layers: x = layer(x, enc_out, causal, src_mask)
        return self.head(x)
    def forward(self, src, tgt_in):
        enc_out, src_mask = self.encode(src)
        return self.decode(tgt_in, enc_out, src_mask)

m3 = Seq2Seq(len(vocab3)).to(dev)
opt = torch.optim.AdamW(m3.parameters(), lr=1e-3)
lossf = nn.CrossEntropyLoss(ignore_index=0)
losses3 = []
for epoch in range(120):
    perm = torch.randperm(len(S), device=dev)
    for i in range(0, len(S), 32):
        idx = perm[i:i + 32]
        logits = m3(S[idx], dec_in[idx])
        loss = lossf(logits.reshape(-1, logits.size(-1)), dec_out[idx].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses3.append(loss.item())
plt.plot(losses3); plt.xlabel("training step"); plt.ylabel("loss"); plt.title("Encoder-decoder loss curve"); plt.savefig("/kaggle/working/phase1/encdec_loss.png", dpi=200); plt.show()

# 5. Generate, one word at a time
m3.eval()
def compress(long_text, max_new=8):
    src = torch.tensor([enc_src(long_text)]).to(dev)
    with torch.no_grad():
        enc_out, src_mask = m3.encode(src)
        ids = [vocab3["<bos>"]]
        for _ in range(max_new):
            nxt = m3.decode(torch.tensor([ids]).to(dev), enc_out, src_mask)[0, -1].argmax().item()
            ids.append(nxt)
            if inv3[nxt] == "<eos>": break
    return " ".join(inv3[i] for i in ids[1:])

right = 0
for p in held:
    s, t = make_pair(*p)
    out = compress(s)
    ok = (out == t.replace("<bos> ", ""))
    right += ok
    if not ok: print("WRONG:", out, "| expected:", t.replace("<bos> ", ""))
print("held-out exact matches:", right, "/", len(held))
for p in held[:3]:
    print(make_pair(*p)[0], "\n  ->", compress(make_pair(*p)[0]), "\n")

# %% notebook cell 11
# 1. Score only the final answer, ignoring operand order
def result_of(text): return text.split("=")[1].split()[0]
ok = 0
for p in held:
    s, t = make_pair(*p)
    ok += result_of(compress(s)) == result_of(t)
print("final answer correct (original split):", ok, "/", len(held))

# 2. Fairer split: hold out BOTH orders of a pair (e.g. 3+7 and 7+3)
random.seed(1)
unordered = sorted({(min(a, b), max(a, b), op) for a, b, op in pairs})
random.shuffle(unordered)
held_u = set(unordered[:10])
held2 = [p for p in pairs if (min(p[0], p[1]), max(p[0], p[1]), p[2]) in held_u]
train2 = [p for p in pairs if p not in held2]

S2 = torch.tensor([enc_src(make_pair(*p)[0]) for p in train2]).to(dev)
T2 = torch.tensor([enc_tgt(make_pair(*p)[1]) for p in train2]).to(dev)
din, dout = T2[:, :-1], T2[:, 1:]

m3 = Seq2Seq(len(vocab3)).to(dev)
opt = torch.optim.AdamW(m3.parameters(), lr=1e-3)
lossf = nn.CrossEntropyLoss(ignore_index=0)
for epoch in range(120):
    perm = torch.randperm(len(S2), device=dev)
    for i in range(0, len(S2), 32):
        idx = perm[i:i + 32]
        logits = m3(S2[idx], din[idx])
        loss = lossf(logits.reshape(-1, logits.size(-1)), dout[idx].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
m3.eval()

exact = answer_ok = 0
for p in held2:
    s, t = make_pair(*p)
    out = compress(s); gold = t.replace("<bos> ", "")
    exact += out == gold
    answer_ok += result_of(out) == result_of(gold)
    if out != gold: print("GOT:", out, "| expected:", gold)
print("fair split, exact match:", exact, "/", len(held2))
print("fair split, final answer correct:", answer_ok, "/", len(held2))

# %% notebook cell 12
pass  # notebook command: !ls /kaggle/working/phase1

# %% notebook cell 13
import torch, os
P = "/kaggle/working/phase1"
torch.save({"state": model.state_dict(), "vocab": vocab},  f"{P}/encoder.pt")
torch.save({"state": lm.state_dict(),    "vocab": vocab2}, f"{P}/decoder.pt")
torch.save({"state": m3.state_dict(),    "vocab": vocab3}, f"{P}/encdec.pt")
print(os.listdir(P))
