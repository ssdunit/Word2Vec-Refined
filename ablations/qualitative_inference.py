"""
Ablations 2 & 3 + Qualitative Inference Demos.

Compares additive (3CosAdd) vs. multiplicative (3CosMul) analogy scoring, benchmarks
exact nearest-neighbor retrieval latency and FP32 memory footprint across all three
checkpoints, and prints 4 live vector-arithmetic inference demos on WikiText-103.
"""

import time
from pathlib import Path
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

HF_REPO = "ssdunit/Word2Vec-Refined"
MODELS_DIR = Path("Saved_Models")
ANALOGY_PATH = Path("data/questions-words.txt")

CHECKPOINTS = [
    ("FINAL_MODEL_TEXT8.pt", "Text8 (d=300)"),
    ("FINAL_MODEL_TEXT8_DIM600.pt", "Text8 (d=600)"),
    ("FINAL_MODEL_WIKI-103.pt", "WikiText-103 (d=300)"),
]


def load_checkpoint(filename, device):
    path = MODELS_DIR / filename
    if not path.exists():
        path = Path(hf_hub_download(repo_id=HF_REPO, filename=filename))

    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        emb = ckpt.target_embeddings.weight.data if hasattr(ckpt, "target_embeddings") else ckpt.embeddings.weight.data
        w2i = getattr(ckpt, "w2i", None)
        i2w = getattr(ckpt, "i2w", None)
    else:
        w2i = ckpt.get("w2i") or ckpt.get("word2idx") or ckpt.get("vocab")
        i2w = ckpt.get("i2w") or ckpt.get("idx2word")
        state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
        emb = next(
            (state[k] for k in ("target_embeddings.weight", "embeddings.weight", "in_embeddings.weight", "weight")
             if k in state and isinstance(state[k], torch.Tensor)),
            None,
        )
        if emb is None:
            emb = next(v for v in state.values() if isinstance(v, torch.Tensor) and v.ndim == 2 and v.is_floating_point())

    if i2w is None and isinstance(w2i, dict):
        i2w = {idx: word for word, idx in w2i.items()}

    return F.normalize(emb.to(device).float(), dim=1), w2i, i2w


def parse_analogies(path, w2i):
    sem, syn = [], []
    is_syn = False
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(":"):
            is_syn = line[1:].strip().lower().startswith("gram")
            continue
        words = line.lower().split()
        if len(words) == 4 and all(w in w2i for w in words):
            (syn if is_syn else sem).append([w2i[w] for w in words])
    return torch.tensor(sem, dtype=torch.long), torch.tensor(syn, dtype=torch.long)


@torch.no_grad()
def eval_solver(emb, questions, solver="3cosadd", batch_size=512):
    questions = questions.to(emb.device)
    t1 = 0
    for i in range(0, len(questions), batch_size):
        b = questions[i : i + batch_size]
        if solver == "3cosadd":
            q = F.normalize(emb[b[:, 1]] - emb[b[:, 0]] + emb[b[:, 2]], dim=1)
            scores = q @ emb.T
        else:
            cos_b = (emb[b[:, 1]] @ emb.T + 1.0) * 0.5
            cos_c = (emb[b[:, 2]] @ emb.T + 1.0) * 0.5
            cos_a = (emb[b[:, 0]] @ emb.T + 1.0) * 0.5
            scores = (cos_b * cos_c) / (cos_a + 1e-6)

        rows = torch.arange(len(b), device=emb.device)
        scores[rows, b[:, 0]] = -1e9
        scores[rows, b[:, 1]] = -1e9
        scores[rows, b[:, 2]] = -1e9

        preds = torch.argmax(scores, dim=1)
        t1 += (preds == b[:, 3]).sum().item()

    return 100.0 * t1 / len(questions)


@torch.no_grad()
def benchmark_latency(emb, num_queries=500):
    queries = F.normalize(torch.randn(num_queries, emb.shape[1], device=emb.device), dim=1)
    for _ in range(20):
        _ = torch.topk(queries[0:1] @ emb.T, k=10)
    if emb.device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for i in range(num_queries):
        _ = torch.topk(queries[i : i + 1] @ emb.T, k=10)
    if emb.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    return (elapsed / num_queries) * 1000.0, num_queries / elapsed


@torch.no_grad()
def run_demos(emb, w2i, i2w):
    demos = [
        ("man", "king", "woman", "Royalty / Gender"),
        ("france", "paris", "germany", "Country -> Capital"),
        ("walk", "walking", "swim", "Verb Gerund (-ing)"),
        ("big", "bigger", "cold", "Adjective Comparative"),
    ]
    rows = []
    for a, b, c, cat in demos:
        if not all(w in w2i for w in (a, b, c)):
            continue
        q = F.normalize(emb[w2i[b]] - emb[w2i[a]] + emb[w2i[c]], dim=0)
        sims = q @ emb.T
        for w in (a, b, c):
            sims[w2i[w]] = -1e9
        vals, idxs = torch.topk(sims, k=3)
        preds = ", ".join(f"`{i2w[idx.item()]}` ({val.item():.3f})" for val, idx in zip(vals, idxs))
        rows.append(f"| {cat} | `{b} - {a} + {c}` | {preds} |")
    return rows


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    solver_rows, latency_rows = [], []
    wiki_data = None

    for fname, label in CHECKPOINTS:
        emb, w2i, i2w = load_checkpoint(fname, device)
        sem_q, syn_q = parse_analogies(ANALOGY_PATH, w2i)
        all_q = torch.cat([sem_q, syn_q], dim=0)

        add_sem = eval_solver(emb, sem_q, "3cosadd")
        add_syn = eval_solver(emb, syn_q, "3cosadd")
        add_tot = eval_solver(emb, all_q, "3cosadd")

        mul_sem = eval_solver(emb, sem_q, "3cosmul")
        mul_syn = eval_solver(emb, syn_q, "3cosmul")
        mul_tot = eval_solver(emb, all_q, "3cosmul")

        solver_rows.append(
            f"| {label} | `3CosAdd` | {add_sem:.2f}% | {add_syn:.2f}% | {add_tot:.2f}% |\n"
            f"| {label} | `3CosMul` | {mul_sem:.2f}% | {mul_syn:.2f}% | **{mul_tot:.2f}%** ({mul_tot - add_tot:+.2f}%) |"
        )

        fp32_mb = (emb.shape[0] * emb.shape[1] * 4) / (1024 ** 2)
        lat_ms, qps = benchmark_latency(emb)
        latency_rows.append(f"| `{fname}` | `{emb.shape[0]:,} × {emb.shape[1]}` | {fp32_mb:.1f} MB | {lat_ms:.2f} ms | {qps:,.0f} q/s |")

        if "WIKI-103" in fname:
            wiki_data = (emb, w2i, i2w)

    print("### Ablation 2: Analogy Scoring Objective (`3CosAdd` vs. `3CosMul`)")
    print("| Model | Solver | Semantic Top-1 | Syntactic Top-1 | Overall Top-1 ($\Delta$) |")
    print("| :--- | :--- | :---: | :---: | :---: |")
    print("\n".join(solver_rows))

    print("\n### Ablation 3: Exact Nearest-Neighbor Retrieval Footprint & Latency")
    print("| Checkpoint | Matrix Shape | FP32 Memory | Top-10 Query Latency | Throughput |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    print("\n".join(latency_rows))

    print("\n### Qualitative Inference Demos (WikiText-103)")
    print("| Relationship | Vector Arithmetic | Top-3 Predictions (Cosine Similarity) |")
    print("| :--- | :--- | :--- |")
    print("\n".join(run_demos(*wiki_data)))


if __name__ == "__main__":
    main()