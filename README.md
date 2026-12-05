# KV Cache Lab: how much memory can a language model forget?

Optional final project for the NLP course (CentraleSupélec / ESSEC, AIDAMS), option 11: *KV cache optimization
for efficient transformer inference*. Individual project by Victor Henz.

- **Live website:** https://kv-cache-lab.streamlit.app (results, error analysis and a demo you can try)
- **Report:** [`report.pdf`](report.pdf) (10 pages; LaTeX source and figure script in [`report/`](report/))

## 1. Overview

When a language model reads a text, every layer stores a **key** and a **value** vector for every token it has
seen, so that later tokens can look back at them (attention) without recomputing them. This store is the
**KV cache**. It grows by one entry per token and per layer, and on long documents it, rather than computation,
is what limits how many users a GPU can serve and how long a document can be. For Llama-3.1-8B it is about 131 kB per
token in fp16, so 4.2 GB for a 32,000-token document.

This project asks how much of that memory can be dropped or squeezed before the model stops answering correctly.
It compares five compression methods with two baselines on Qwen2.5-0.5B-Instruct. The baselines are the **full
cache** (reference) and **no cache** (recompute everything, the speed floor). The methods are a **sliding window**
that keeps the first tokens and the most recent ones (StreamingLLM), **attention-guided eviction** that keeps the
tokens that received the most attention (H2O), **question-aware eviction** that reads the whole prompt and keeps
what the question attends to (SnapKV), and **quantization** to 8 or 4 bits with the newest tokens kept exact, with
keys grouped per token or per channel (KIVI). vLLM, the production serving engine, is the reference for speed.

The transformer forward pass, the attention, every cache and the quantization are written by hand in this
repository. Hugging Face is used only to load the weights and as a correctness reference: with the full cache,
the hand-written engine reproduces Hugging Face's logits and greedy outputs token for token (tested).

Answers are tested on needle-in-a-haystack questions (a 5-digit number hidden at a known depth in a long
document), with and without decoys (other names with their own numbers), at 1,000 to 4,000 tokens, plus perplexity on real Wikipedia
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
- `multikey`: "The special magic number for violin is 48152." plus three decoy sentences that give numbers for other words.

Factors, all crossed: 2 kinds x 3 lengths (1,000 / 2,000 / 4,000 tokens) x 5 needle depths (10% to 90%) x
question position (after the document only, or also before it). Validation and test use different seeds, so no
task appears in both. Generation is deterministic: same config, same tasks. `make data` saves them to
`data/processed/tasks_*.jsonl` for inspection.

## 4. Model architecture

Model: **Qwen2.5-0.5B-Instruct** (24 layers, 14 query heads, 2 key/value heads of size 64, grouped-query
attention). Its full cache is about 12.3 kB per token in fp16.

| Part | File | What it does |
| --- | --- | --- |
| Engine | `src/engine.py` | Hand-written Qwen2 forward pass: RMSNorm, rotary positions, grouped-query attention over the cache, MLP. Reads the prompt in chunks; after each chunk the cache may evict. Also `generate` (greedy) and `perplexity`. |
| Cache interface | `models/utils.py` | `KVCache`: stores rotated keys and values, original positions and attention received; `quantize`/`dequantize` with real 4-bit packing. |
| Full cache, sliding window | `models/baseline.py` | Keep everything, or the first `n_sink` tokens plus the most recent ones. |
| Heavy hitters, SnapKV, quantized | `models/advanced.py` | Keep sinks, a recent window and the tokens with the most accumulated attention; or read the whole prompt and keep what the question (last 32 tokens) attends to (SnapKV); or keep every token at 8/4 bits except the newest `residual` tokens, with keys grouped per token or per channel (KIVI). |
| Method settings | `src/methods.py` | `MethodSpec`: one plain description of a method; budgets are a share of the prompt length. |

Design choices worth knowing:

- Keys are stored **after** rotation, so a token keeps its true position when others are evicted.
- One eviction decision per layer, shared by all heads (simpler, rectangular tensors; per-head eviction is future work).
- Memory counts keys and values (plus quantization scales, plus attention scores for heavy hitters, which need
  them). The engine runs in fp32 for exact comparison with Hugging Face, so "% of the full cache" is against an
  fp32 cache; against an fp16 cache, 8-bit takes about 59% and per-channel 4-bit about 36%.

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

**vLLM reference.** `notebooks/kaggle_vllm.ipynb` runs the same test questions through vLLM on an NVIDIA GPU
(Kaggle or Colab; the reported run used the same Colab T4) and writes `vllm_results_<dtype>.json`. Copy it into
`artifacts/main/` and run `make report`.

**Results** (Qwen2.5-0.5B-Instruct, fp32, one Tesla T4 on Google Colab; 120 test tasks; full tables, breakdowns by
depth, length and question position, ablations and error counts in `artifacts/main/results.md`; the website shows
them interactively):

| Method | Tasks | Accuracy [95% CI] | Peak cache vs full | Cache while answering vs full | Peak cache (MB) | Needle kept | TTFT (s) | ms/token | p vs full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 120 | 91.7% [86.7%, 96.7%] | 100.0% | 100.0% | 56.7 | 100.0% | 0.97 | 37.9 |  |
| heavy-hitter 12% sink4 recent0.50 | 120 | 0.0% [0.0%, 0.0%] | 26.7% | 26.7% | 13.1 | 10.4% | 0.77 | 43.6 | 1.54e-33 |
| heavy-hitter 25% sink0 recent0.50 | 120 | 20.0% [13.3%, 27.5%] | 39.2% | 39.2% | 20.2 | 38.3% | 0.84 | 43.3 | 6.62e-24 |
| heavy-hitter 25% sink4 recent0.50 | 120 | 20.0% [13.3%, 27.5%] | 39.2% | 39.2% | 20.2 | 37.4% | 0.83 | 43.8 | 6.62e-24 |
| heavy-hitter 50% sink4 recent0.50 | 120 | 19.2% [12.5%, 26.7%] | 64.3% | 64.3% | 34.4 | 56.0% | 0.93 | 43.5 | 2.91e-25 |
| int4 g32 r0 | 120 | 13.3% [7.5%, 20.0%] | 15.6% | 15.6% | 8.9 | 100.0% | 1.03 | 65.2 | 1.01e-28 |
| int4 g32 r32 keys-per-channel | 120 | 93.3% [88.3%, 97.5%] | 18.1% | 17.8% | 9.9 | 100.0% | 1.20 | 51.0 | 0.5 |
| int4 g32 r32 | 120 | 31.7% [23.3%, 40.8%] | 17.1% | 17.1% | 9.5 | 100.0% | 1.03 | 66.2 | 7.75e-20 |
| int8 g32 r32 | 120 | 93.3% [89.1%, 97.5%] | 29.4% | 29.4% | 16.5 | 100.0% | 1.02 | 59.5 | 0.5 |
| no cache | 20 | 100.0% [100.0%, 100.0%] | 100.0% | 100.0% | 24.8 | 100.0% | 0.34 | 350.8 | 1 |
| snapkv 12% w32 | 120 | 51.7% [43.3%, 60.8%] | 99.7% | 12.7% | 56.5 | 72.3% | 1.27 | 37.6 | 7.11e-15 |
| snapkv 25% w32 | 120 | 79.2% [71.7%, 86.7%] | 99.7% | 25.2% | 56.5 | 84.7% | 1.41 | 37.7 | 6.1e-05 |
| snapkv 50% w32 | 120 | 90.8% [85.8%, 95.8%] | 99.7% | 50.1% | 56.5 | 93.5% | 1.41 | 37.8 | 1 |
| window 12% sink4 | 120 | 19.2% [12.5%, 26.7%] | 26.6% | 26.6% | 13.1 | 15.6% | 0.76 | 42.1 | 3.38e-24 |
| window 25% sink0 | 120 | 0.8% [0.0%, 2.5%] | 38.8% | 38.8% | 20.1 | 20.0% | 0.83 | 34.3 | 3.08e-33 |
| window 25% sink4 | 120 | 20.0% [13.3%, 27.5%] | 39.0% | 39.0% | 20.1 | 20.0% | 0.82 | 42.8 | 6.62e-24 |
| window 50% sink4 | 120 | 54.2% [45.8%, 63.3%] | 64.0% | 64.0% | 34.3 | 47.4% | 0.92 | 41.8 | 5.68e-10 |

Perplexity on WikiText-103 (8 texts of 2,048 tokens read in chunks of 64):

| Method | Texts | Perplexity [95% CI] |
| --- | --- | --- |
| full | 8 | 13.06 [10.32, 16.06] |
| window 12% sink4 | 8 | 14.82 [11.91, 17.68] |
| window 25% sink4 | 8 | 13.91 [11.04, 16.83] |
| heavy-hitter 12% sink4 recent0.50 | 8 | 14.40 [11.54, 17.25] |
| heavy-hitter 25% sink4 recent0.50 | 8 | 13.63 [10.82, 16.56] |
| int8 g32 r32 | 8 | 13.27 [10.45, 16.29] |
| int4 g32 r32 | 8 | 47.04 [36.03, 58.28] |
| int4 g32 r32 keys-per-channel | 8 | 13.16 [10.39, 16.16] |

![Accuracy against memory](artifacts/main/accuracy_vs_memory.png)

![Accuracy by needle position](artifacts/main/accuracy_by_depth.png)

What the results say (runs 2 and 3):

1. **4-bit works once keys are quantized per channel**: 93.3% correct at 18% of the fp32 cache, the same as the full
   cache (91.7%, McNemar p = 0.5) and as 8-bit (93.3% at 29%); perplexity 13.16 vs 13.06. With per-token keys, 4 bits
   gave 31.7% and perplexity 47 (p = 2e-20 between the two): a few key channels hold very large values, and a shared
   per-token scale crushes every other channel. This reproduces the central claim of KIVI.
2. **8-bit keys and values cost nothing measurable** either: 93.3% at 29% of the memory, perplexity 13.27.
3. **Streaming eviction keeps only what is recent.** Sliding windows answer only when the needle is in the kept recent
   part (100% at depth 0.9, 0% at depths 0.1 to 0.7 for a 25% budget). Almost every eviction error is "needle evicted".
4. **Attention sinks are essential**: without the first 4 tokens the 25% window falls from 20.0% to 0.8% (p = 2e-7),
   reproducing StreamingLLM. Heavy hitters keep the sinks anyway, so explicit sinks change nothing for them (p = 1).
5. **Attention accumulated while reading does not help retrieval**: heavy hitters at 50% score 19.2% vs 54.2% for the
   plain window (p = 5e-13). They rank tokens before the question is read.
6. **Letting the question choose fixes eviction**: SnapKV, which reads the whole prompt and keeps what the question
   attends to, answers 51.7% / 79.2% / 90.8% at 12.5% / 25% / 50% of the cache, against 0% / 20.0% / 19.2% for heavy
   hitters (p < 1e-17 at every budget); at 50% it matches the full cache (p = 1). The price: the whole prompt is held
   once while reading (peak 100%); memory falls only for answering. Its errors are mostly "digits corrupted": part of
   the number survives. It works better on longer texts (25% budget: 62.5% at 1,000 tokens, 92.5% at 4,000).
7. **Compression is not free in time without fused kernels**: quantized caches take 51 to 66 ms per token vs 38 ms,
   because the hand-written cache dequantizes at every step. No cache at all is 9 times slower (351 ms per token).
8. **vLLM gives the same answers, much faster**: on the same 120 tasks and the same T4, vLLM 0.34 (fp16, PagedAttention)
   scores 91.7%, exactly like the hand-written full cache (McNemar p = 1), with a first token in 24 ms instead of 0.97 s and 6.8 ms
   per token instead of 38 ms. The gap most likely comes from fused GPU kernels and fp16, not the cache logic.
9. **Results hold on real text**: on WikiText haystacks, full cache, SnapKV 25% and per-channel 4-bit all answer 20/20;
   window, heavy hitters and per-token 4-bit answer 20 to 25%.
10. **Perplexity hides retrieval failures**: evicting 75% of the text raises perplexity only from 13.1 to 13.6-13.9, while
   retrieval falls from 92% to 20%.

Caveat: "peak cache vs full" for eviction methods includes one 256-token chunk being read on top of the budget, so a
25% budget peaks at about 39%.

## 7. Demo

```bash
make demo            # or: streamlit run app.py
```

Open http://localhost:8501. Pick an example (a pass key in 1,000 tokens, or a magic number among decoys) or
paste or upload your own text, choose a cache method and a memory budget, and press *Answer*. The page shows the
answer with the chosen cache and with the full cache (with right/wrong when the answer is known), the peak cache
memory, time to first token, time per next token, the model size, and the document coloured by what the cache
still remembers: kept, kept in some layers only, or evicted, with the answer outlined. Empty, oversized or
non-text input gives a message, not an error.

The demo is page 5 of the project website, which also explains the whole project in nine pages: introduction,
model and tasks, methods (with an interactive view of which words each method keeps), results (interactive charts),
the demo, error analysis (real wrong answers), every decision from `docs/LOG.md` with its reason, method and limits,
and the report. The site reads `artifacts/main` (or `KVC_RESULTS`), so new runs appear without changing it. It is
deployed at https://kv-cache-lab.streamlit.app.

## 8. Docker

```bash
docker build -t kv-cache-lab .        # or: make docker-build  (downloads the model into the image)
docker run -p 8501:8501 kv-cache-lab  # or: make docker-run
```

The image runs on CPU; answers take a few seconds per document. If port 8501 is already in use, map another one:
`docker run -p 8503:8501 kv-cache-lab`, then open http://localhost:8503.

## 9. Project structure

```
app.py                 website and demo (Streamlit); pages in web/views/
train.py               experiment entry point
configs/               config.yaml (main), quick.yaml (smoke test), baseline.yaml (baselines only)
data/scripts/          download.py: WikiText-103 and task files
models/                utils.py (cache interface, quantization), baseline.py, advanced.py
src/                   engine.py, methods.py, preprocessing.py, training.py, evaluation.py, inference.py, reporting.py
web/                   website: navigation, data loading, layout, one module per page in views/
artifacts/main/        results of the reported runs: results.md, raw answers, errors.csv, reviewed errors, vLLM
notebooks/             exploration.ipynb, analysis.ipynb, kaggle_vllm.ipynb
tests/                 unit tests (engine vs Hugging Face, caches, tasks, metrics, runner, report, demo)
docs/                  LOG.md (decisions and why), GLOSSARY.md (terms)
report/                report.tex and make_figures.py (figures of the report)
report.pdf             technical report
Makefile, Dockerfile, requirements.txt, pyproject.toml (ruff, pytest)
```

## 10. Future work

- SnapKV: keep the neighbours of every selected token (its typical error is a truncated number), and score tokens
  while reading when the question comes first, to remove its reading peak.
- Combine question-aware eviction with per-channel 4-bit keys.
- Per-head eviction (one decision per layer here) and fused kernels (dequantizing in plain PyTorch makes quantized
  caches smaller but slower).
- Larger models (1B-13B), contexts up to 32K tokens, batched requests, LongBench-style questions and summaries.

## 11. References

1. A. Vaswani et al. Attention Is All You Need. NeurIPS 2017.
2. W. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM). SOSP 2023.
3. G. Xiao et al. Efficient Streaming Language Models with Attention Sinks (StreamingLLM). ICLR 2024.
4. Z. Zhang et al. H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. NeurIPS 2023.
5. Z. Liu et al. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. ICML 2024.
6. Y. Li et al. SnapKV: LLM Knows What You Are Looking for Before Generation. NeurIPS 2024.
7. C. Hooper et al. KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization. NeurIPS 2024.
8. N. Shazeer. Fast Transformer Decoding: One Write-Head is All You Need (multi-query attention). arXiv 2019.
9. J. Ainslie et al. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP 2023.
10. T. Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS 2022.
11. J. Su et al. RoFormer: Enhanced Transformer with Rotary Position Embedding. Neurocomputing 2024.
12. C.-P. Hsieh et al. RULER: What's the Real Context Size of Your Long-Context Language Models? COLM 2024.
13. A. Mohtashami and M. Jaggi. Landmark Attention: Random-Access Infinite Context Length for Transformers (passkey retrieval). NeurIPS 2023.
14. S. Merity et al. Pointer Sentinel Mixture Models (WikiText-103). ICLR 2017.
15. Qwen Team. Qwen2.5 Technical Report. arXiv 2024.

The report lists all 20 references with full details.
