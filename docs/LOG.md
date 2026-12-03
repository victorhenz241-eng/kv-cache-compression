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
