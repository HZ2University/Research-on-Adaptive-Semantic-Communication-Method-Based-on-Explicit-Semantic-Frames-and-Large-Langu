# Semantic Communication with LDPC + LLM (Best-of)

**Repository:** [HZ2University/Research-on-Adaptive-Semantic-Communication-Method-Based-on-Explicit-Semantic-Frames-and-Large-Langu](https://github.com/HZ2University/Research-on-Adaptive-Semantic-Communication-Method-Based-on-Explicit-Semantic-Frames-and-Large-Langu)

本项目对应论文研究方向：**基于显式语义帧与大语言模型的自适应语义通信**。仓库在端到端链路中对比「弱传统比特通信」「LDPC 软译码」与「LDPC + 语义帧 + 多候选 LLM 修复 + 复合保真度择优」，并在多种信道模型下扫描 SNR、输出 BER/语义/MTE 等多类指标及图表。

English summary: end-to-end **text semantic communication** simulations that compare a weak digital baseline, **LDPC + BPSK + log-BP decoding**, and a proposed **LDPC + explicit five-slot semantic frame + LLM-based repair** with **composite-fidelity best-of** over multiple decoding/reconstruction paths. Channels include **AWGN**, **burst**, **impulsive**, and **block erasure**. Core code lives in [`semantic_comm/`](semantic_comm/).

---

## Method overview

### Three evaluated systems

| Label | Meaning (high level) |
|--------|---------------------|
| **G1 Baseline** | UTF-8 text → (optional Hamming **(7,4)** or **uncoded** BPSK) → channel → hard decisions → recovered text |
| **G2 LDPC** | Same text bitstream transmitted with **LDPC + BPSK** → **soft BP** decoding → recovered text |
| **G3 Proposed (hybrid)** | Semantic path: LLM builds a **compact frame** (five slots: intent / subject / verb / object / modifiers) with CRC / redundancy options, sent over the **same LDPC physical layer** as G2. At the receiver, several **candidates** (e.g. literal LDPC, LM-repair, frame-repair, full semantic reconstruction) compete; **CompositeBestOfSelector** picks one using a weighted mix of **BERTScore F1**, **BLEU-4** (possibly sqrt/cbrt display), and **SBERT cosine** (related to SER). An optional **Oracle SBERT** curve picks whichever candidate is closer to the ground-truth embedding—**evaluation-only upper bound**. |

Plots in `semantic_comm/results/` use legends such as *Baseline (Hamming+AWGN)*, *LDPC (Soft BP)*, *LDPC + LLM Semantic (Best-of)*; the concrete G1 coder is controlled by **`--baseline-coding`** (see below).

### High-level signal flow (G3)

```mermaid
flowchart LR
  TX[Source text] --> ENC[LLM semantic encoder]
  ENC --> FRAME[Five-slot compact frame]
  FRAME --> BITS[Binary payload]
  BITS --> LDPC[LDPC encode + BPSK]
  LDPC --> CH[Channel]
  CH --> BP[BP decode + frame parse]
  BP --> CAND[Repair / reconstruct candidates]
  CAND --> SEL[Composite best-of]
  SEL --> OUT[Received text]
```

---

## Channels and source impairments

- **`awgn`** — additive Gaussian noise after BPSK.
- **`burst`**, **`impulsive`**, **`block_erasure`** — non-AWGN behaviours implemented in [`semantic_comm/channel/nonawgn.py`](semantic_comm/channel/nonawgn.py) (used to stress classical BP under mismatch).
- **`--channel all`** — runs all four channel kinds and writes per-channel JSON/figures plus combined comparisons.

**Source-side noise** (before transmission) is controlled by `--source-noise` among `none | typo | paraphrase | dropout`, with `--source-noise-rate` and `--source-noise-seed`. This tests robustness when the **input text is already noisy** while the digital baseline must carry errors transparently.

---

## Metrics (evaluation)

Computed in [`semantic_comm/metrics/evaluator.py`](semantic_comm/metrics/evaluator.py) and exported to JSON/figures:

- **BER** — bit error rate on the information bitstream (where applicable).
- **Semantic error rate (SER)** / **semantic accuracy** — SBERT-based consistency with the reference sentence.
- **BERTScore F1**, **BLEU-4** (smoothed; raw and display-transformed).
- **Perplexity** — reference-free score using **DistilGPT2** (optional with `--no-perplexity` to skip loading).

**Important:** the **G3 selector** uses **reference-aware** scores (same family of metrics vs ground truth) during **offline experiments**. For a **blind receiver** you must replace or approximate this with reference-free criteria (e.g. perplexity-only); align claims in publications with the setting you actually use.

---

## Installation

- **Python** 3.10–3.12 recommended.
- **GPU** strongly recommended for Qwen, BERTScore, and sentence-transformers at full corpus size.
- On Windows, use `python -X utf8` when running scripts to reduce encoding issues with UTF-8 corpora.

```bash
cd semantic_comm
pip install -r requirements.txt
```

Install a **CUDA** build of PyTorch matching your driver, for example ([PyTorch wheels](https://download.pytorch.org/whl/cu121)):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

First runs may download Hugging Face models (**Qwen**, evaluators, etc.) into your local cache—ensure sufficient disk space.

**Optional prefetch** (from repo root): [`download_assets.py`](download_assets.py) can pull SQuAD, SBERT MiniLM weights, etc., into predictable local paths referenced by [`semantic_comm/prepare_local_resources.py`](semantic_comm/prepare_local_resources.py) / `config.py`.

---

## Quick start

All commands assume `cd semantic_comm` first.

```bash
# Fast sanity check (~20 SQuAD questions)
python -X utf8 experiment.py --quick

# Minimal smoke test (few sentences; tiny may skip heavy plotting—see script behaviour)
python -X utf8 experiment.py --tiny

# Full-style run but only AWGN
python -X utf8 experiment.py --channel awgn

# Custom SNR list (use = when negatives are parsed by your shell)
python -X utf8 experiment.py --snr-list=-8,-5,-3,-1,1,3,8 --channel awgn

# Stronger classical baseline instead of uncoded G1
python -X utf8 experiment.py --baseline-coding hamming74 --channel awgn

# Rule-based recon instead of LLM (fast ablation)
python -X utf8 experiment.py --no-llm

# Reduce VRAM: force heavy models to CPU (much slower)
python -X utf8 experiment.py --time-for-space --quick
```

### Outputs

By default results go to **`semantic_comm/results/`** (override with `--results-dir`):

- `experiment_results.json` — aggregated run.
- `<channel>/experiment_results.json` — per-channel breakdown when `--channel all`.
- PNG metric grids and comparison plots (regenerated when plotting is enabled).

### Replot from JSON only

```bash
cd semantic_comm
python visualize.py results/experiment_results.json
python visualize.py --replot-all results --plot-no-oracle
```

### Interactive one-shot demo

```bash
python demo.py
```

---

## Default hyper-parameters (editable in code)

Defined at the top of [`semantic_comm/experiment.py`](semantic_comm/experiment.py) (`DEFAULT_*`). CLI overrides these when passed.

| Symbol | Typical role |
|--------|----------------|
| `DEFAULT_SNR_DB_LIST` | SNR sweep in dB |
| `DEFAULT_CHANNEL` | `all` or a single channel name |
| `DEFAULT_SOURCE_NOISE` / `_RATE` / `_SEED` | Source-side perturbation |
| `DEFAULT_BASELINE_CODING` | `none` (uncoded BPSK) vs `hamming74` |
| `DEFAULT_MODEL` | Hugging Face id for semantic encode/repair (≥ **1.5B** suggested for stable five-slot extraction) |
| `DEFAULT_W_BERTSCORE` / `_W_BLEU` / `_W_SBERT` / `_W_BER` | Composite best-of weights (defaults **0.2 / 0.1 / 0.7 / 0**, sum need not be 1—you may normalize in analysis) |
| `DEFAULT_BLEU_DISPLAY` | `identity` \| `sqrt` \| `cbrt` for monotone display scaling |
| `DEFAULT_CORPUS_PATH` | One sentence per line UTF-8 `.txt`; or rely on `--corpus-txt` / `data/default_corpus_path.txt` |

Use `python experiment.py -h` for the **full argparse** list (oracle toggle, LM-repair/frame-repair ablations, BLEU display, `--no-perplexity`, corpus switches such as `--favorable`, `--long-article`, etc.).

---

## Project layout

| Path | Role |
|------|------|
| [`semantic_comm/experiment.py`](semantic_comm/experiment.py) | Main experiment driver: G1/G2/G3 + metrics + plotting hooks |
| [`semantic_comm/visualize.py`](semantic_comm/visualize.py) | Standalone replotting from saved JSON |
| [`semantic_comm/systems/llm_semantic.py`](semantic_comm/systems/llm_semantic.py) | Semantic frame modem (TX/RX, repairs) |
| [`semantic_comm/systems/best_of_selector.py`](semantic_comm/systems/best_of_selector.py) | Composite fidelity + oracle helper |
| [`semantic_comm/systems/traditional.py`](semantic_comm/systems/traditional.py) | Baseline digital text ↔ bits |
| [`semantic_comm/channel/`](semantic_comm/channel/) | AWGN, LDPC+BPSK, non-AWGN channels, source noise |
| [`semantic_comm/metrics/`](semantic_comm/metrics/) | SBERT, BERTScore, BLEU, perplexity, batch eval |
| [`semantic_comm/data/`](semantic_comm/data/) | Default corpus pointer, sample `.txt`, optional SQuAD JSON |
| [`semantic_comm/results/`](semantic_comm/results/) | Example JSON + figures (regenerable) |
| [`models/`](models/) | Small tokenizer/config snapshots only; **full weights are not stored in git** |
| [`download_assets.py`](download_assets.py) | Optional bulk download helper |

---

## Reproducibility and fairness notes

- Set seeds where the script exposes them (e.g. source noise seed); LLM sampling may still introduce variance if any stochastic decoding is enabled—check `LLMSemanticSystem` settings for your run.
- When reporting **G1**, state clearly whether you use **`hamming74`** or **`none`** baseline; legends in some plots are generic.
- Separately report **compute cost** (wall time, VRAM): G3 invokes multiple neural models—the gain is not free in latency or energy.

---

## Citation

If you use this repository in research, please cite **your paper / technical report** and the third-party models and datasets you load (e.g. Qwen, sentence-transformers, BERTScore, SQuAD) according to their licenses.

---

## License

Replace this section with an explicit license (e.g. MIT) if you redistribute the bundle. Respect **SQuAD** and other bundled data licences when mirroring datasets.
