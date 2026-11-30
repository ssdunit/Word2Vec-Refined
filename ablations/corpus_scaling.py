"""
Ablation 1: Corpus Scale & Embedding Dimension Scaling Benchmark.

Evaluates FINAL_MODEL_TEXT8.pt (17M, d=300), FINAL_MODEL_TEXT8_DIM600.pt (17M, d=600),
and FINAL_MODEL_WIKI-103.pt (103M, d=300) on the Google Analogy dataset (questions-words.txt)
using 3CosAdd, reporting vocabulary coverage, Semantic/Syntactic Top-1, and Overall Top-1/Top-5.
"""

import urllib.request
from pathlib import Path
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

HF_REPO = "ssdunit/Word2Vec-Refined"
MODELS_DIR = Path("Saved_Models")
ANALOGY_PATH = Path("data/questions-words.txt")
ANALOGY_URL = "https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt"

CHECKPOINTS = [
    ("FINAL_MODEL_TEXT8.pt", "Text8", "17M"),
    ("FINAL_MODEL_TEXT8_DIM600.pt", "Text8", "17M"),
    ("FINAL_MODEL_WIKI-103.pt", "WikiText-103", "103M"),
]


def get_analogy_file():
    ANALOGY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not ANALOGY_PATH.exists():
        urllib.request.urlretrieve(ANALOGY_URL, ANALOGY_PATH)
    return ANALOGY_PATH


def load_checkpoint(filename, device):
    path = MODELS_DIR / filename
    if not path.exists():
        path = Path(hf_hub_download(repo_id=HF_REPO, filename=filename))

    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        emb = ckpt.target_embeddings.weight.data if hasattr(ckpt, "target_embeddings") else ckpt.embeddings.weight.data
        w2i = getattr(ckpt, "w2i", None)
    else:
        w2i = ckpt.get("w2i") or ckpt.get("word2idx") or ckpt.get("vocab")
        state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
        emb = next(
            (state[k] for k in ("target_embeddings.weight", "embeddings.weight", "in_embeddings.weight", "weight")
             if k in state and isinstance(state[k], torch.Tensor)),
            None,
        )
        if emb is None:
            emb = next(v for v in state.values() if isinstance(v, torch.Tensor) and v.ndim == 2 and v.is_floating_point())

    return F.normalize(emb.to(device).float(), dim=1), w2i


def parse_analogies(path, w2i):
    sem, syn, total = [], [], 0
    is_syn = False
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(":"):
            is_syn = line[1:].strip().lower().startswith("gram")
            continue
        words = line.lower().split()
        if len(words) == 4:
            total += 1
            if all(w in w2i for w in words):
                (syn if is_syn else sem).append([w2i[w] for w in words])
    return torch.tensor(sem, dtype=torch.long), torch.tensor(syn, dtype=torch.long), total


@torch.no_grad()
def eval_3cosadd(emb, questions, batch_size=512):
    questions = questions.to(emb.device)
    t1, t5 = 0, 0
    for i in range(0, len(questions), batch_size):
        b = questions[i : i + batch_size]
        q = F.normalize(emb[b[:, 1]] - emb[b[:, 0]] + emb[b[:, 2]], dim=1)
        scores = q @ emb.T

        rows = torch.arange(len(b), device=emb.device)
        scores[rows, b[:, 0]] = -1e9
        scores[rows, b[:, 1]] = -1e9
        scores[rows, b[:, 2]] = -1e9

        top5 = torch.topk(scores, k=5, dim=1).indices
        t1 += (top5[:, 0] == b[:, 3]).sum().item()
        t5 += (top5 == b[:, 3].unsqueeze(1)).any(dim=1).sum().item()

    n = len(questions)
    return 100.0 * t1 / n, 100.0 * t5 / n


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    analogy_file = get_analogy_file()

    print("| Checkpoint | Corpus | Tokens | Dim | Vocab | Coverage | Semantic Top-1 | Syntactic Top-1 | Overall Top-1 | Overall Top-5 |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for fname, corpus, tokens in CHECKPOINTS:
        emb, w2i = load_checkpoint(fname, device)
        sem_q, syn_q, total_q = parse_analogies(analogy_file, w2i)
        all_q = torch.cat([sem_q, syn_q], dim=0)

        sem_t1, _ = eval_3cosadd(emb, sem_q)
        syn_t1, _ = eval_3cosadd(emb, syn_q)
        tot_t1, tot_t5 = eval_3cosadd(emb, all_q)
        cov = 100.0 * len(all_q) / total_q

        print(
            f"| `{fname}` | {corpus} | {tokens} | {emb.shape[1]} | {emb.shape[0]:,} | "
            f"{len(all_q):,}/{total_q:,} ({cov:.1f}%) | {sem_t1:.2f}% | {syn_t1:.2f}% | **{tot_t1:.2f}%** | {tot_t5:.2f}% |"
        )


if __name__ == "__main__":
    main()