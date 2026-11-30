# Word2Vec-Refined: Skip-Gram with Negative Sampling from Scratch

[![Datasets](https://img.shields.io/badge/Datasets-Text8%20%7C%20WikiText--103-blue)](https://huggingface.co/datasets/Salesforce/wikitext)

A from-scratch PyTorch implementation of Mikolov et al.'s **Skip-Gram with Negative Sampling (SGNS)** architecture (*Efficient Estimation of Word Representations in Vector Space*, ICLR 2013; *Distributed Representations of Words and Phrases and their Compositionality*, NeurIPS 2013), trained and benchmarked across **Text8 (17M tokens)** and **WikiText-103 (103M tokens)**.

Pre-trained model checkpoints (`FINAL_MODEL_TEXT8.pt`, `FINAL_MODEL_TEXT8_DIM600.pt`, and `FINAL_MODEL_WIKI-103.pt`) are hosted on Hugging Face Hub at [`ssdunit/Word2Vec-Refined`](https://huggingface.co/ssdunit/Word2Vec-Refined).

---
## Repository Structure
```text
├── src/
│   ├── data.py                  # Hugging Face dataset loader, vocabulary builder & Mikolov subsampling
│   ├── train.py                 # SkipGram SGNS PyTorch module & batched training loop
│   ├── evaluate.py              # Cosine similarity top-k semantic analogy solver
│   └── main.py                  # Interactive CLI entrypoint for training & inference
├── ablations/
│   ├── corpus_scaling.py        # Corpus scale (17M vs. 103M) & embedding dimension (d=300 vs. d=600) benchmark
│   └── qualitative_inference.py # 3CosAdd vs. 3CosMul solver comparison, retrieval latency & live demos
├── results/
│   ├── analogy_royalty.png      # 2D Gram-Schmidt subspace projection: king - man + woman
│   ├── analogy_capitals.png     # 2D Gram-Schmidt subspace projection: paris - france + germany
│   ├── analogy_verbs.png        # 2D Gram-Schmidt subspace projection: walking - walk + swim
│   ├── clusters_pca.png         # Global linear structure (2D PCA across 4 semantic/syntactic groups)
│   ├── clusters_tsne.png        # Local neighborhood clusters (2D t-SNE across 4 semantic/syntactic groups)
│   ├── logs/                    # Epoch-by-epoch SGNS training loss and runtime logs
│   └── screenshots/             # Interactive CLI analogy evaluation screenshots
├── paper_notes.md               # Notes & complexity derivations from Mikolov et al. (2013)
└── README.md
```
---

## Core Mathematical Formulations

### 1. Skip-Gram with Negative Sampling (SGNS) Objective (`src/train.py`)
Instead of computing a computationally expensive full-vocabulary softmax ($O(|V|)$ per update), the model maintains two separate embedding matrices—center/target embeddings $W_{\text{target}} \in \mathbb{R}^{|V| \times D}$ and context embeddings $W_{\text{context}} \in \mathbb{R}^{|V| \times D}$—and frames training as binary logistic regression distinguishing true context pairs $(w_t, w_c)$ from $k$ randomly drawn noise words $\{w_{n,1}, \dots, w_{n,k}\}$:

$$\mathcal{L}_{\text{SGNS}}(w_t, w_c) = -\log \sigma\left(\mathbf{v}_{w_c}'^{\top} \mathbf{v}_{w_t}\right) - \sum_{i=1}^{k} \log \sigma\left(-\mathbf{v}_{w_{n,i}}'^{\top} \mathbf{v}_{w_t}\right)$$

where $\sigma(x) = \frac{1}{1 + e^{-x}}$, $\mathbf{v}_{w_t}$ is the target embedding initialized uniformly in $[-\frac{0.5}{D}, \frac{0.5}{D}]$, and $\mathbf{v}_{w_c}'$ is the zero-initialized context embedding ($k=5$ negative samples per positive pair, optimized via Adam with $\text{lr}=10^{-3}$).

### 2. Frequent-Word Subsampling & Dynamic Context Windows (`src/data.py`)
High-frequency stop words (e.g., *"the"*, *"of"*, *"and"*) carry minimal semantic signal while dominating gradient updates. Each token $w$ with empirical corpus frequency $f(w)$ is retained with probability:

$$P_{\text{keep}}(w) = \sqrt{\frac{f(w)}{t} + 1} \cdot \frac{t}{f(w)}, \quad t = 10^{-3}$$

For each retained center word at index $i$, an effective context radius $R \sim \mathcal{U}\{1, \dots, 5\}$ is sampled dynamically, implicitly assigning higher expected weight to adjacent words than to distant context tokens.

### 3. Linear Analogy Solvers (`ablations/`)
All evaluation scripts L2-normalize the learned target matrix $\hat{\mathbf{v}}_w = \frac{\mathbf{v}_w}{\|\mathbf{v}_w\|_2}$ so inner products equal cosine similarity $\cos(\mathbf{u}, \mathbf{v}) = \hat{\mathbf{u}}^{\top}\hat{\mathbf{v}}$. Given an analogy query *$a$ is to $b$ as $c$ is to $d$* (excluding $\{a, b, c\}$ from candidate outputs):

* **Additive Offset (`3CosAdd` — Mikolov et al., 2013):**
  $$\hat{d} = \arg\max_{w \notin \{a,b,c\}} \cos\left(\hat{\mathbf{v}}_w,\, \hat{\mathbf{v}}_b - \hat{\mathbf{v}}_a + \hat{\mathbf{v}}_c\right)$$

* **Multiplicative Offset (`3CosMul` — Levy & Goldberg, 2014):** Rescales cosine similarities from $[-1, 1]$ to $[0, 1]$ via $\widetilde{\cos}(\mathbf{u}, \mathbf{v}) = \frac{\cos(\mathbf{u}, \mathbf{v}) + 1}{2}$ to prevent a single large similarity term from dominating the sum:
  $$\hat{d} = \arg\max_{w \notin \{a,b,c\}} \frac{\widetilde{\cos}(\hat{\mathbf{v}}_w, \hat{\mathbf{v}}_b) \cdot \widetilde{\cos}(\hat{\mathbf{v}}_w, \hat{\mathbf{v}}_c)}{\widetilde{\cos}(\hat{\mathbf{v}}_w, \hat{\mathbf{v}}_a) + \epsilon}, \quad \epsilon = 10^{-6}$$

---

## Embedding Space Geometry & Visual Inference

### 1. Linear Vector Subtraction ($\mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c \approx \mathbf{v}_d$)
To visualize vector arithmetic without PCA distortion across unrelated axes, learned WikiText-103 embeddings are projected onto the exact 2D orthonormal Gram-Schmidt plane spanned by $\mathbf{e}_1 = \frac{\mathbf{v}_b - \mathbf{v}_a}{\|\mathbf{v}_b - \mathbf{v}_a\|_2}$ and orthogonalized $\mathbf{e}_2 \perp \mathbf{e}_1$ in the direction of $(\mathbf{v}_c - \mathbf{v}_a)$:

<p align="center">
  <img src="results/analogy_royalty.png" width="650" alt="Gender Royalty Analogy"><br>
  <img src="results/analogy_capitals.png" width="650" alt="Country Capital Analogy"><br>
  <img src="results/analogy_verbs.png" width="650" alt="Verb Gerund Analogy">
</p>

### 2. Global Linear Structure (PCA) vs. Local Neighborhoods (t-SNE)
Projection of 41 probe words across four semantic and syntactic categories (*Countries & Capitals*, *Royalty & Family*, *Verb Tenses*, and *Science & Computing*):

<p align="center">
  <img src="results/clusters_pca.png" width="650" alt="2D PCA Semantic and Syntactic Clusters"><br>
  <img src="results/clusters_tsne.png" width="650" alt="2D t-SNE Semantic and Syntactic Clusters">
</p>

---

## Quantitative Benchmarks & Ablation Studies

Reproducible ablation scripts are located in [`ablations/`](ablations/) and evaluate checkpoints against the standard **Google Analogy Dataset** (`questions-words.txt`, 19,544 questions split into Semantic relationships and `: gram*` Syntactic morphology sections).

### 1. Corpus Scale vs. Embedding Dimension Scaling (`ablations/corpus_scaling.py`)
**Methodology:** Filters `questions-words.txt` to pairs where all four tokens exist within each model's 30,000-word vocabulary (**Coverage**), then evaluates batched `3CosAdd` retrieval across Semantic Top-1, Syntactic Top-1, Overall Top-1, and Overall Top-5 accuracy:

| Checkpoint | Corpus | Tokens | Dim | Vocab | Coverage | Semantic Top-1 | Syntactic Top-1 | Overall Top-1 | Overall Top-5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FINAL_MODEL_TEXT8.pt` | Text8 | 17M | 300 | 30,000 | 12,121/19,544 (62.0%) | 9.44% | 14.62% | **12.90%** | 24.08% |
| `FINAL_MODEL_TEXT8_DIM600.pt` | Text8 | 17M | 600 | 30,000 | 12,121/19,544 (62.0%) | 12.45% | 17.11% | **15.57%** | 28.86% |
| `FINAL_MODEL_WIKI-103.pt` | WikiText-103 | 103M | 300 | 30,000 | 12,170/19,544 (62.3%) | 31.26% | 44.42% | **40.19%** | **61.63%** |

**Key Takeaway:** Scaling corpus size by $6\times$ more than **triples** Top-1 analogy accuracy (`12.90%` $\rightarrow$ `40.19%`, `61.63%` Top-5) at zero inference overhead, whereas doubling embedding dimensionality on a fixed 17M corpus yields only `+2.67%` while doubling memory and latency.

---

### 2. Analogy Scoring Objective: `3CosAdd` vs. `3CosMul` (`ablations/qualitative_inference.py`)
**Methodology:** Evaluates every checkpoint on the exact same in-vocabulary question set under both `3CosAdd` and `3CosMul`, measuring Top-1 accuracy delta ($\Delta = \text{Acc}_{\text{3CosMul}} - \text{Acc}_{\text{3CosAdd}}$):

| Model | Solver | Semantic Top-1 | Syntactic Top-1 | Overall Top-1 ($\Delta$) |
| :--- | :--- | :---: | :---: | :---: |
| Text8 ($d=300$) | `3CosAdd` | 9.44% | 14.62% | **12.90%** |
| Text8 ($d=300$) | `3CosMul` | 9.11% | 12.62% | 11.46% (-1.44%) |
| Text8 ($d=600$) | `3CosAdd` | 12.45% | 17.11% | **15.57%** |
| Text8 ($d=600$) | `3CosMul` | 11.50% | 15.78% | 14.36% (-1.20%) |
| WikiText-103 ($d=300$) | `3CosAdd` | 31.26% | 44.42% | **40.19%** |
| WikiText-103 ($d=300$) | `3CosMul` | 28.53% | 40.47% | 36.63% (-3.56%) |

**Key Takeaway:** On a 30k vocabulary trained via SGNS, `3CosAdd` consistently outperforms `3CosMul` (`+1.20%` to `+3.56%`), as rescaling cosine similarities to $[0, 1]$ compresses angular separation among dense local neighbors.

---

### 3. Exact Nearest-Neighbor Retrieval Footprint & Latency (`ablations/qualitative_inference.py`)
**Methodology:** Measures raw FP32 tensor footprint ($|V| \times D \times 4\text{ bytes}$) and times 500 sequential single-query exact `torch.topk(..., k=10)` matrix-vector scans across the full 30,000-word vocabulary after 20 cache-warmup iterations:

| Checkpoint | Matrix Shape | FP32 Memory | Top-10 Query Latency | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| `FINAL_MODEL_TEXT8.pt` | `30,000 × 300` | 34.3 MB | 2.52 ms | 397 q/s |
| `FINAL_MODEL_TEXT8_DIM600.pt` | `30,000 × 600` | 68.7 MB | 4.87 ms | 205 q/s |
| `FINAL_MODEL_WIKI-103.pt` | `30,000 × 300` | 34.3 MB | 2.46 ms | 406 q/s |

---

### 4. Qualitative Inference Examples (`FINAL_MODEL_WIKI-103.pt`)
Top-3 nearest neighbors (excluding query inputs) under `3CosAdd`:

| Relationship | Vector Arithmetic | Top-3 Predictions (Cosine Similarity) |
| :--- | :--- | :--- |
| Royalty / Gender | `king - man + woman` | `throne` (0.474), `consort` (0.451), `queen` (0.422) |
| Country $\rightarrow$ Capital | `paris - france + germany` | `berlin` (0.582), `munich` (0.541), `frankfurt` (0.486) |
| Verb Gerund (`-ing`) | `walking - walk + swim` | `pelagic` (0.404), `swimming` (0.374), `scuba` (0.351) |
| Adjective Comparative | `bigger - big + cold` | `colder` (0.415), `warmer` (0.395), `cooler` (0.389) |

### 5. Training Convergence & Compute Cost
All checkpoints were trained for 3 epochs (`batch_size=2048`, `Adam lr=1e-3`, `k=5` negative samples) on CUDA GPU:

| Checkpoint | Corpus | Dim | Epoch 1 Loss | Epoch 2 Loss | Epoch 3 Loss | Total Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `FINAL_MODEL_TEXT8.pt` | Text8 (17M) | 300 | 1.5893 | 1.4113 | **1.3528** | 9m 50s |
| `FINAL_MODEL_TEXT8_DIM600.pt` | Text8 (17M) | 600 | 1.5555 | 1.3816 | **1.3304** | 24m 16s |
| `FINAL_MODEL_WIKI-103.pt` | WikiText-103 (103M) | 300 | 1.3746 | 1.2942 | **1.2832** | 1h 31m 00s |

<details>
<summary><b>View Interactive CLI Analogy Runs & Training Logs</b></summary>
<br>

**WikiText-103 (`d=300`) — Live Analogy Inference (`src/main.py`)**
<p align="center">
  <img src="results/screenshots/WIKI-103_Model_AnagramTest1.png" width="650" alt="WikiText-103 Analogy Test 1"><br>
  <img src="results/screenshots/WIKI-103_Model_AnagramTest2.png" width="650" alt="WikiText-103 Analogy Test 2">
</p>

**Text8 (`d=600` & `d=300`) — Live Analogy Inference**
<p align="center">
  <img src="results/screenshots/Text8_Dim600_Model_AnagramTest1.png" width="650" alt="Text8 Dim600 Analogy Test 1"><br>
  <img src="results/screenshots/Text8_Dim600_Model_AnagramTest2.png" width="650" alt="Text8 Dim600 Analogy Test 2"><br>
  <img src="results/screenshots/Text8_Model_AnagramTest.png" width="650" alt="Text8 Dim300 Analogy Test">
</p>

Full epoch-by-epoch logs are archived in [`results/logs/`](results/logs/).
</details>

---

## Quickstart

### 1. Local Setup
```bash
git clone https://github.com/ssdunit/Word2Vec-Refined.git
cd Word2Vec-Refined
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install torch datasets huggingface_hub tqdm
```

### 2. Interactive Training & Analogy CLI
`src/main.py` automatically streams **WikiText-103** (`Salesforce/wikitext`) or **Text8** (`afmck/text8`) via Hugging Face `datasets` and provides an interactive CLI for training (`T`) or analogy inference (`U`):
```bash
python src/main.py
```

### 3. Reproducing Ablations & Benchmarks
Both scripts in `ablations/` automatically pull pre-trained weights from Hugging Face Hub if `Saved_Models/` is not present locally:
```bash
python ablations/corpus_scaling.py
python ablations/qualitative_inference.py
```