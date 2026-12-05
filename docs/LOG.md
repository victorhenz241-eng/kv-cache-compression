# Work log

Every decision and the reason for it. Newest run last.

## Run 1 (3 December 2026): the whole pipeline, offline

| # | Decision | Why |
| --- | --- | --- |
| 1 | Topic: KV cache compression (option 11 of the brief) | Professor's advice for a software engineering CV |
| 2 | Model: Qwen2.5-0.5B-Instruct | Runs on a laptop, small cache, fits any free GPU; weekend deadline |
| 3 | Hand-written forward pass; Hugging Face only for weights and as reference | Full control of cache and attention; the brief values implementing core logic |
| 4 | Engine checked against Hugging Face: logits within 1e-4 and identical greedy tokens (tiny random model); `make check-model` repeats it on the real weights | Every compression number depends on the full-cache engine being exact |
| 5 | Keys stored after rotary position encoding | A kept token keeps its true position after others are evicted |
| 6 | Prompt read in chunks of 256 tokens; eviction between chunks | The cache never holds the whole document, so peak memory really falls |
| 7 | One eviction decision per layer for all heads | Rectangular tensors, simpler code; noted as a limitation |
| 8 | 4-bit codes packed two per byte | Memory numbers are real bytes, not a formula |
| 9 | Quantized cache keeps the newest tokens exact (residual) | KIVI's idea; tested as an ablation |
| 10 | Tasks generated offline (passkey, multi-key with distractors), plus WikiText-103 | Known needle position explains every error; no fragile downloads; perplexity is a listed metric |
| 11 | Validation and test tasks use different seeds | No test task influences any setting |
| 12 | Every answer saved immediately; runs resume | A closed laptop or a lost Kaggle session costs nothing |
| 13 | Automatic error categories from most to least specific cause, plus a hand-review column | The brief asks for 100+ categorised errors; the hand review checks the automatic labels |
| 14 | Engine runs in fp32 | Exact comparison with Hugging Face; memory ratios stated against fp32 |
| 15 | Demo in Streamlit | The brief asks for Streamlit or Gradio, port 8501 |

## Not verified in run 1

- The real model was not run: the build machine cannot reach huggingface.co. All tests use a tiny random Qwen2.
  `make check-model` on the Mac is the first thing to run.
- Docker image not built (no Docker on the build machine).
- Notebooks written but not executed.
- The Kaggle vLLM notebook was not run.

## Run 2 (3 December 2026): real model on a Colab T4

| # | Decision | Why |
| --- | --- | --- |
| 16 | Runs on Google Colab (T4) instead of the Mac or Kaggle | Kaggle GPUs need phone verification on this account; Colab gave a T4 at once |
| 17 | Engine check compares with plain greedy decoding (`repetition_penalty=1.0`) | On the real weights logits matched exactly (max difference 0.0) but 3 of 4 generations differed: Qwen2.5's generation config applies a 1.1 repetition penalty even without sampling |
| 18 | Answers may be 24 tokens long instead of 12 | With 4-bit caches the model wrote "The special magic number for ... is" first and ran out of tokens; the limit measured wordiness, not memory |
| 19 | Full experiment run once: 60 validation, 120 test, 20 real-text tasks, 8 perplexity texts | Results in `artifacts/main/`; about 45 minutes on the T4 |

Tuning picked: 4 sink tokens for the window (tied with 16; the first wins), half the heavy-hitter budget for recent
tokens (tied with 0.75), group size 32 for 4-bit (21.7% vs 16.7% on validation).

## Run 3 (3 December 2026): two fixes suggested by run 2

| # | Decision | Why |
| --- | --- | --- |
| 20 | vLLM 0.34 reference run on the same T4 | Production baseline; 91.7%, same as our full cache (p = 1) |
| 21 | New method `snapkv`: read the whole prompt, score each token by the attention from the last 32 prompt tokens (the question), smooth over 7 neighbours, keep the best plus the question; evict once | Heavy hitters lost the needle because they ranked tokens before the question was read (finding 5). Cost: the whole prompt is in memory once while reading, so the report shows memory while answering as a new column |
| 22 | New option `key_axis: channel` for quantized caches: keys share a scale per channel over 32 tokens (KIVI); values stay per token; tokens leave the exact tail in whole blocks of 32 | 4-bit failed (finding 2); keys have a few channels with very large values that stretch a per-token scale |
| 23 | No tuning for the two new methods: paper defaults (window 32, pooling 7; group 32, residual 32) | Keeps the test set untouched; the fixes are judged as published |
| 24 | Rerun only the new methods: result files are per method and resumable, so old methods are not recomputed | Same tasks and seeds, so every comparison stays paired |

## Error review (3 December 2026)

| # | Decision | Why |
| --- | --- | --- |
| 25 | Check the automatic error categories on 120 wrong answers (at least two per method and category, seed 2026), saved in `artifacts/main/errors_reviewed.csv` | The brief asks for 100+ categorised errors; a rule nobody checks is only an assumption. Result after a second pass: 111/120 agree (92.5%); 9 changed (5 half-evicted needles counted as kept; 2 damaged decoys under 4-bit; 2 repetition loops). The second pass, prompted by the author's questions, fixed wrong notes (rows 18, 19, 29, 30, 39, 97), reverted one weak change (row 61) and renamed "look-alike" to "decoy" |
| 26 | Keep the automatic rule for every count; report the review as its accuracy | Changing the rule after reading the test answers would tune it on the test set |

## Run 3 results (3 December 2026)

| # | Decision | Why |
| --- | --- | --- |
| 27 | Run 3 restarted on a fresh Colab T4 after the first session was shut down; only the 4 new methods ran (resumable files) | Same tasks and seeds, so every comparison stays paired |
| 28 | Report both fixes as confirmed: per-channel 4-bit 93.3% (vs 31.7% per token, p = 2e-20); SnapKV 25% 79.2% and 50% 90.8% (vs 20.0% and 19.2% for heavy hitters) | The two failure explanations from run 2 were right; the fixes are the papers' settings, untuned |
| 29 | The reviewed error sample stays the 120 drawn from run 2 | It measures the automatic rule; adding run 3's errors would not change what is being measured |

## Submission (4 December 2026)

| # | Decision | Why |
| --- | --- | --- |
| 30 | No video; the submission is the GitHub link posted on the course website | The professor's instruction |

## Website review (5 December 2026)

| # | Decision | Why |
| --- | --- | --- |
| 31 | Read the whole site as a first-time reader and fix what it found: two places showed per-token 4-bit at 93% instead of 31.7% (the method lookup returned the per-channel run), a stale real-text caption, an empty speed chart (log scale on bars), overlapping chart labels, a missing colour legend | A reader must never see a number that contradicts the tables |
| 32 | The overview figure plots memory while answering, with the peak while reading as a hollow dot | Plotting only the peak put SnapKV next to the full cache and hid what it saves |
| 33 | Table highlights only among methods as accurate as the full cache (McNemar p >= 0.05) | Otherwise per-token 4-bit was highlighted for saving memory by failing |
| 34 | Speed chart on a linear scale, the no-cache bar cut at the edge with its value written | A log scale made the 1.3 to 1.7x slowdown of quantized caches hard to read |
