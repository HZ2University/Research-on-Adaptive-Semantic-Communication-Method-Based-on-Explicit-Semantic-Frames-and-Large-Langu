# Semantic Communication with LDPC + LLM (Best-of)

**Repository:** [HZ2University/Research-on-Adaptive-Semantic-Communication-Method-Based-on-Explicit-Semantic-Frames-and-Large-Langu](https://github.com/HZ2University/Research-on-Adaptive-Semantic-Communication-Method-Based-on-Explicit-Semantic-Frames-and-Large-Langu)

End-to-end **text semantic communication** experiments: classical **LDPC + BPSK** over configurable channels (**AWGN**, **burst**, **impulsive**, **block erasure**), compared to a weak digital baseline and a proposed **LDPC + explicit semantic frame + LLM repair**, with **composite-fidelity best-of** selection among decoded / reconstructed candidates.

Core code lives under [`semantic_comm/`](semantic_comm/).

## Highlights

- **Three-way comparison**: weak baseline (`Hamming` or uncoded BPSK, configurable) vs **LDPC soft BP** vs **LDPC + LLM semantic (Best-of)**.
- **Explicit 5-slot semantic frame** at the transmitter (intent, subject, verb, object, modifiers) with CRC / redundancy options — see [`systems/llm_semantic.py`](semantic_comm/systems/llm_semantic.py).
- **Multi-channel simulation** and SNR sweeps — see [`experiment.py`](semantic_comm/experiment.py) and [`channel/`](semantic_comm/channel/).
- **Metrics**: BER, semantic error rate, semantic accuracy, BERTScore F1, BLEU-4, SBERT cosine, DistilGPT2 perplexity (configurable).
- **Oracle SBERT curve** optional in plots as an upper bound for analysis.

## Requirements

- Python **3.10–3.12** recommended (PyTorch stacks vary by version).
- **NVIDIA GPU** strongly recommended for Qwen + BERTScore + sentence-transformers at paper scale.

Install dependencies:

```bash
cd semantic_comm
pip install -r requirements.txt
# GPU PyTorch example (CUDA 12.1 wheels — adjust to your CUDA):
# pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Additional runtime downloads (datasets / HF models) occur on first use.

## Quick start

From repo root:

```bash
cd semantic_comm
python -X utf8 experiment.py --quick
```

Smoke test:

```bash
python -X utf8 experiment.py --tiny --skip-deepsc
```

Re-plot saved JSON results (without re-running experiments):

```bash
python visualize.py --path results
```

Interactive demo (single sentence):

```bash
python demo.py
```

Defaults (SNR list, channel, corpus, baseline coding, LLM checkpoint) are set at the top of [`experiment.py`](semantic_comm/experiment.py) (`DEFAULT_*`). Override via CLI (`python experiment.py -h`).

## Repository layout

| Path | Role |
|------|------|
| `semantic_comm/experiment.py` | Main sweep: G1 baseline, G2 LDPC, G3 hybrid + oracle |
| `semantic_comm/visualize.py` | Figures from `results/*.json` |
| `semantic_comm/channel/` | AWGN, non-AWGN, LDPC+BPSK, source noise |
| `semantic_comm/systems/` | Traditional modem, LLM semantic system, best-of selector |
| `semantic_comm/metrics/` | Evaluation (SBERT, BERTScore, BLEU, perplexity, …) |
| `semantic_comm/data/` | Sample corpus paths / optional SQuAD JSON |
| `semantic_comm/results/` | Example `experiment_results.json` per channel |
| `download_assets.py` | Optional helper to fetch assets |
| `models/` | Small tokenizer-side files only; **full weights are not committed** |

## Experimental note (best-of)

The hybrid **composite best-of** scorer uses **reference-aware** fidelity (BERTScore, BLEU, SBERT-style terms) keyed to the ground-truth sentence during **offline evaluation**. For a **deployment story without side information**, you need a blind selector (e.g. perplexity-only or other surrogates) — the codebase documents both motivations; align paper claims with the mode you ship.

## Citation

If you use this code in research, cite your manuscript and optionally the datasets/models you pull from Hugging Face (e.g. Qwen, sentence-transformers, bert-score).

## License

Specify your license here (e.g. MIT). If this repo bundles third-party data (e.g. SQuAD), keep their redistribution terms.
