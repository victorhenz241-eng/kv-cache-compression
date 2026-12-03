# KV Cache Lab: how much memory can a language model forget?

Optional final project for the NLP course (CentraleSupélec / ESSEC, AIDAMS), option 11: *KV cache optimization
for efficient transformer inference*. Individual project by Victor Henz.

## 1. Overview

When a language model reads a text, every layer stores a **key** and a **value** vector for every token it has
seen, so that later tokens can look back at them (attention) without recomputing them. This store is the
**KV cache**. It grows by one entry per token and per layer, and on long documents it, rather than computation,
is what limits how many users a GPU can serve and how long a document can be. For Llama-3-8B it is 128 KB per
token in fp16, so 4 GB for a 32,000-token document.

This project asks how much of that memory can be dropped or squeezed before the model stops answering correctly.
It compares six ways of handling the cache on Qwen2.5-0.5B-Instruct: the **full cache** (reference), **no cache**
(recompute everything, the speed floor), a **sliding window** that keeps the first tokens and the most recent ones
(StreamingLLM), **attention-guided eviction** that keeps the tokens that received the most attention (H2O), and
**quantization** to 8 or 4 bits with the newest tokens kept exact (KIVI-style). vLLM, the production serving
engine, is the reference for speed.

The transformer forward pass, the attention, every cache and the quantization are written by hand in this
repository. Hugging Face is used only to load the weights and as a correctness reference: with the full cache,
the hand-written engine reproduces Hugging Face's logits and greedy outputs token for token (tested).

Answers are tested on needle-in-a-haystack questions (a 5-digit number hidden at a known depth in a long
document), with and without look-alike distractors, at 1,000 to 4,000 tokens, plus perplexity on real Wikipedia
text. Knowing where the answer is makes every error explainable: the error analysis can tell whether a cache
evicted the answer or kept it and the model still failed.

## 2. Installation

Prerequisites: Python 3.10 or newer, `make`, about 3 GB of disk. A GPU is optional: everything runs on an Apple
Silicon Mac (MPS) or a CPU. Docker is only needed for the container. The vLLM reference needs an NVIDIA GPU
(Kaggle, see section 6).

```bash
git clone https://github.com/victorhenz241-eng/kv-cache-compression.git
cd kv-cache-compression
make setup          # creates .venv and installs requirements.txt
make test           # offline unit tests on a tiny random model
make data           # downloads WikiText-103 (real text) and writes the task files
make check-model    # the hand-written engine must match Hugging Face on the real weights
```

`KVC_DEVICE=cpu` (or `mps`, `cuda`) forces a device.

## 3. Dataset

| Set | Size | Source | Used for |
| --- | --- | --- | --- |
| Validation tasks | 60 | Generated, seed 1001 | Choosing each method's settings |
| Test tasks | 120 | Generated, seed 2002 | All reported accuracy numbers |
| Real-text tasks | 20 | Generated needles in WikiText-103 sentences | Checking results hold on real text |
| WikiText-103 test split | 8 texts x 2,048 tokens | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) | Perplexity |

Tasks (`src/preprocessing.py`) follow passkey retrieval (Mohtashami and Jaggi, 2023) and RULER (Hsieh et al.,
2024). Each one is a haystack of filler sentences with one **needle** sentence holding a 5-digit number:

- `passkey`: "The pass key is 48152. Remember it." Question: "What is the pass key?"
- `multikey`: "The special magic number for violin is 48152." plus three look-alike sentences for other words.

Factors, all crossed: 2 kinds x 3 lengths (1,000 / 2,000 / 4,000 tokens) x 5 needle depths (10% to 90%) x
question position (after the document only, or also before it). Validation and test use different seeds, so no
task appears in both. Generation is deterministic: same config, same tasks. `make data` saves them to
`data/processed/tasks_*.jsonl` for inspection.

## 4. Model architecture

Model: **Qwen2.5-0.5B-Instruct** (24 layers, 14 query heads, 2 key/value heads of size 64, grouped-query
attention). Its full cache is 12 KB per token in fp16.

| Part | File | What it does |
| --- | --- | --- |
| Engine | `src/engine.py` | Hand-written Qwen2 forward pass: RMSNorm, rotary positions, grouped-query attention over the cache, MLP. Reads the prompt in chunks; after each chunk the cache may evict. Also `generate` (greedy) and `perplexity`. |
| Cache interface | `models/utils.py` | `KVCache`: stores rotated keys and values, original positions and attention received; `quantize`/`dequantize` with real 4-bit packing. |
| Full cache, sliding window | `models/baseline.py` | Keep everything, or the first `n_sink` tokens plus the most recent ones. |
| Heavy hitters, quantized | `models/advanced.py` | Keep sinks, a recent window and the tokens with the most accumulated attention; or keep every token at 8/4 bits except the newest `residual` tokens. |
| Method settings | `src/methods.py` | `MethodSpec`: one plain description of a method; budgets are a share of the prompt length. |

Design choices worth knowing:

- Keys are stored **after** rotation, so a token keeps its true position when others are evicted.
- One eviction decision per layer, shared by all heads (simpler, rectangular tensors; per-head eviction is future work).
- Memory counts keys and values (plus quantization scales, plus attention scores for heavy hitters, which need
  them). The engine runs in fp32 for exact comparison with Hugging Face, so "% of the full cache" is against an
  fp32 cache; against fp16, int8 is roughly half and int4 a quarter.

Settings tuned on validation tasks only (`tuning` in `configs/config.yaml`): number of sink tokens for the window,
share of the budget kept for recent tokens for heavy hitters, group size for 4-bit quantization.

## 5. Training

No weights are trained: the project changes how a fixed model remembers, not what it knows. "Training" here
means tuning each method's settings on validation tasks, then running the test methods once.

```bash
python train.py --config configs/config.yaml                 # every stage, resumable (= make experiments)
python train.py --config configs/quick.yaml                  # every stage on a few tasks (= make quick)
python train.py --config configs/config.yaml --stages test   # one stage
```

Stages: `tune` (validation), `test`, `real_text` (WikiText haystack), `perplexity`. Every answer is saved as soon as
it is produced (`artifacts/<name>/runs/`), so an interrupted run resumes where it stopped. Seeds are fixed.

## 6. Evaluation

| Metric | Why |
| --- | --- |
| Accuracy (exact 5-digit match) with 95% bootstrap interval | The question has one right answer; no partial credit for a wrong number |
| Peak cache memory, MB and % of the full cache | The quantity compression is meant to reduce; peak, not final, because the peak decides what fits |
| Needle kept (% of needle tokens still in the cache) | Separates "the cache forgot" from "the model failed" |
| Time to first token, ms per next token | Speed cost or gain of each method |
| Perplexity on WikiText-103 read in chunks | Quality on real text, without depending on one question format |
| Exact McNemar test between methods on the same tasks | Whether a difference is real or noise |

Ablations reported (`artifacts/main/results.md`): memory budget (12.5 / 25 / 50%), attention-guided vs recency
eviction at each budget, attention sinks on/off for both eviction methods, 8 vs 4 bits, exact recent tokens on/off
for 4 bits, question before the document, document length, needle depth, synthetic vs real-text haystack.

Errors are sorted automatically (`src/evaluation.py`), most specific cause first: needle evicted, no number in the
answer, gave a distractor's number, digits corrupted (edit distance at most 2), needle kept but wrong answer.
`make errors` writes `errors.csv` with an empty `checked_category` column for the hand review.

**vLLM reference.** `notebooks/kaggle_vllm.ipynb` runs the same test questions through vLLM on a Kaggle GPU and
writes `vllm_results_<dtype>.json`. Copy it into `artifacts/main/` and run `make report`.

**Results:** produced by `make experiments`; see `artifacts/main/results.md` and the two charts there.

## 7. Demo

```bash
make demo            # or: streamlit run app.py
```

Open http://localhost:8501. Pick an example (a pass key in 1,000 tokens, or a magic number among look-alikes) or
paste or upload your own text, choose a cache method and a memory budget, and press *Answer*. The page shows the
answer with the chosen cache and with the full cache (with right/wrong when the answer is known), the peak cache
memory, time to first token, time per next token, the model size, and the document coloured by what the cache
still remembers: kept, kept in some layers only, or evicted, with the answer outlined. Empty, oversized or
non-text input gives a message, not an error.

## 8. Docker

```bash
docker build -t kv-cache-lab .        # or: make docker-build  (downloads the model into the image)
docker run -p 8501:8501 kv-cache-lab  # or: make docker-run
```

The image runs on CPU; answers take a few seconds per document.

## 9. Project structure

```
app.py                 demo (Streamlit)
train.py               experiment entry point
configs/               config.yaml (main), quick.yaml (smoke test), baseline.yaml (baselines only)
data/scripts/          download.py: WikiText-103 and task files
models/                utils.py (cache interface, quantization), baseline.py, advanced.py
src/                   engine.py, methods.py, preprocessing.py, training.py, evaluation.py, inference.py, reporting.py
notebooks/             exploration.ipynb, analysis.ipynb, kaggle_vllm.ipynb
tests/                 unit tests (engine vs Hugging Face, caches, tasks, metrics, runner, report, demo)
docs/                  LOG.md (decisions and why), GLOSSARY.md (terms)
Makefile, Dockerfile, requirements.txt, pyproject.toml (ruff, pytest)
report.pdf             technical report
```

## 10. Future work

- Per-head eviction, and question-aware selection (SnapKV) instead of accumulated attention.
- Fused kernels: dequantizing in plain PyTorch makes quantized caches smaller but slower.
- Combine eviction and quantization.
- Larger models and longer documents on a GPU; LongBench-style real questions.

## 11. References

1. A. Vaswani et al. Attention Is All You Need. NeurIPS 2017.
2. W. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM). SOSP 2023.
3. G. Xiao et al. Efficient Streaming Language Models with Attention Sinks (StreamingLLM). ICLR 2024.
4. Z. Zhang et al. H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. NeurIPS 2023.
5. Z. Liu et al. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. ICML 2024.
6. Y. Li et al. SnapKV: LLM Knows What You Are Looking for Before Generation. 2024.
7. N. Shazeer. Fast Transformer Decoding: One Write-Head is All You Need (multi-query attention). 2019.
8. J. Ainslie et al. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP 2023.
9. T. Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS 2022.
10. J. Su et al. RoFormer: Enhanced Transformer with Rotary Position Embedding. 2021.
11. C.-P. Hsieh et al. RULER: What's the Real Context Size of Your Long-Context Language Models? 2024.
12. A. Mohtashami and M. Jaggi. Landmark Attention: Random-Access Infinite Context Length for Transformers (passkey retrieval). 2023.
13. S. Merity et al. Pointer Sentinel Mixture Models (WikiText-103). 2016.
14. Qwen Team. Qwen2.5 Technical Report. 2024.

Check each reference against the paper before submitting the report.
