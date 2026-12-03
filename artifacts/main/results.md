# Results: main

All numbers are on test tasks unless stated. Accuracy = exact number recalled.

## Main results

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

## Accuracy by needle depth

| Method | depth 0.1 | depth 0.3 | depth 0.5 | depth 0.7 | depth 0.9 |
| --- | --- | --- | --- | --- | --- |
| full | 95.8% | 100.0% | 83.3% | 87.5% | 91.7% |
| heavy-hitter 12% sink4 recent0.50 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| heavy-hitter 25% sink0 recent0.50 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| heavy-hitter 25% sink4 recent0.50 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| heavy-hitter 50% sink4 recent0.50 | 0.0% | 0.0% | 0.0% | 0.0% | 95.8% |
| int4 g32 r0 | 16.7% | 16.7% | 8.3% | 16.7% | 8.3% |
| int4 g32 r32 keys-per-channel | 95.8% | 100.0% | 87.5% | 87.5% | 95.8% |
| int4 g32 r32 | 33.3% | 25.0% | 37.5% | 33.3% | 29.2% |
| int8 g32 r32 | 95.8% | 100.0% | 91.7% | 87.5% | 91.7% |
| no cache | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| snapkv 12% w32 | 54.2% | 58.3% | 45.8% | 54.2% | 45.8% |
| snapkv 25% w32 | 83.3% | 91.7% | 75.0% | 62.5% | 83.3% |
| snapkv 50% w32 | 95.8% | 100.0% | 87.5% | 79.2% | 91.7% |
| window 12% sink4 | 0.0% | 0.0% | 0.0% | 0.0% | 95.8% |
| window 25% sink0 | 0.0% | 0.0% | 0.0% | 0.0% | 4.2% |
| window 25% sink4 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| window 50% sink4 | 0.0% | 0.0% | 75.0% | 95.8% | 100.0% |

## Accuracy by document length (tokens)

| Method | len 1000 | len 2000 | len 4000 |
| --- | --- | --- | --- |
| full | 95.0% | 87.5% | 92.5% |
| heavy-hitter 12% sink4 recent0.50 | 0.0% | 0.0% | 0.0% |
| heavy-hitter 25% sink0 recent0.50 | 20.0% | 20.0% | 20.0% |
| heavy-hitter 25% sink4 recent0.50 | 20.0% | 20.0% | 20.0% |
| heavy-hitter 50% sink4 recent0.50 | 20.0% | 20.0% | 17.5% |
| int4 g32 r0 | 27.5% | 12.5% | 0.0% |
| int4 g32 r32 keys-per-channel | 95.0% | 90.0% | 95.0% |
| int4 g32 r32 | 67.5% | 27.5% | 0.0% |
| int8 g32 r32 | 97.5% | 90.0% | 92.5% |
| no cache | 100.0% |  |  |
| snapkv 12% w32 | 7.5% | 62.5% | 85.0% |
| snapkv 25% w32 | 62.5% | 82.5% | 92.5% |
| snapkv 50% w32 | 90.0% | 90.0% | 92.5% |
| window 12% sink4 | 17.5% | 20.0% | 20.0% |
| window 25% sink0 | 0.0% | 0.0% | 2.5% |
| window 25% sink4 | 20.0% | 20.0% | 20.0% |
| window 50% sink4 | 55.0% | 50.0% | 57.5% |

## Question before the document as well as after

| Method | q first: False | q first: True |
| --- | --- | --- |
| full | 83.3% | 100.0% |
| heavy-hitter 12% sink4 recent0.50 | 0.0% | 0.0% |
| heavy-hitter 25% sink0 recent0.50 | 20.0% | 20.0% |
| heavy-hitter 25% sink4 recent0.50 | 20.0% | 20.0% |
| heavy-hitter 50% sink4 recent0.50 | 18.3% | 20.0% |
| int4 g32 r0 | 15.0% | 11.7% |
| int4 g32 r32 keys-per-channel | 86.7% | 100.0% |
| int4 g32 r32 | 25.0% | 38.3% |
| int8 g32 r32 | 86.7% | 100.0% |
| no cache | 100.0% | 100.0% |
| snapkv 12% w32 | 48.3% | 55.0% |
| snapkv 25% w32 | 71.7% | 86.7% |
| snapkv 50% w32 | 83.3% | 98.3% |
| window 12% sink4 | 18.3% | 20.0% |
| window 25% sink0 | 0.0% | 1.7% |
| window 25% sink4 | 20.0% | 20.0% |
| window 50% sink4 | 50.0% | 58.3% |

## Ablations (paired McNemar tests)

| Ablation | A | B | Accuracy A | Accuracy B | p |
| --- | --- | --- | --- | --- | --- |
| attention vs recency at 12.5% | heavy-hitter 12% sink4 recent0.50 | window 12% sink4 | 0.0% | 19.2% | 2.38e-07 |
| attention vs recency at 25.0% | heavy-hitter 25% sink0 recent0.50 | window 25% sink0 | 20.0% | 0.8% | 2.38e-07 |
| attention vs recency at 25.0% | heavy-hitter 25% sink4 recent0.50 | window 25% sink4 | 20.0% | 20.0% | 1 |
| attention vs recency at 50.0% | heavy-hitter 50% sink4 recent0.50 | window 50% sink4 | 19.2% | 54.2% | 4.55e-13 |
| attention sinks (window) | window 25% sink4 | window 25% sink0 | 20.0% | 0.8% | 2.38e-07 |
| attention sinks (heavy_hitter) | heavy-hitter 25% sink4 recent0.50 | heavy-hitter 25% sink0 recent0.50 | 20.0% | 20.0% | 1 |
| 8 vs 4 bits | int8 g32 r32 | int4 g32 r32 | 93.3% | 31.7% | 2.04e-21 |
| exact recent tokens (int4) | int4 g32 r32 | int4 g32 r0 | 31.7% | 13.3% | 0.000113 |
| keys per channel vs per token (int4) | int4 g32 r32 keys-per-channel | int4 g32 r32 | 93.3% | 31.7% | 2.04e-20 |
| question-aware vs streaming eviction at 12.5% | snapkv 12% w32 | heavy-hitter 12% sink4 recent0.50 | 51.7% | 0.0% | 4.34e-19 |
| question-aware vs streaming eviction at 25.0% | snapkv 25% w32 | heavy-hitter 25% sink4 recent0.50 | 79.2% | 20.0% | 5.24e-18 |
| question-aware vs streaming eviction at 50.0% | snapkv 50% w32 | heavy-hitter 50% sink4 recent0.50 | 90.8% | 19.2% | 5.75e-25 |

## Errors by category

| Method | Errors | needle evicted | no number in the answer | gave a distractor's number | digits corrupted | needle kept, wrong answer |
| --- | --- | --- | --- | --- | --- | --- |
| full | 10 | 0 | 0 | 10 | 0 | 0 |
| heavy-hitter 12% sink4 recent0.50 | 120 | 120 | 0 | 0 | 0 | 0 |
| heavy-hitter 25% sink0 recent0.50 | 96 | 93 | 0 | 1 | 0 | 2 |
| heavy-hitter 25% sink4 recent0.50 | 96 | 93 | 0 | 1 | 0 | 2 |
| heavy-hitter 50% sink4 recent0.50 | 97 | 57 | 0 | 2 | 3 | 35 |
| int4 g32 r0 | 104 | 0 | 85 | 6 | 8 | 5 |
| int4 g32 r32 keys-per-channel | 8 | 0 | 0 | 8 | 0 | 0 |
| int4 g32 r32 | 82 | 0 | 66 | 4 | 5 | 7 |
| int8 g32 r32 | 8 | 0 | 0 | 8 | 0 | 0 |
| no cache | 0 | 0 | 0 | 0 | 0 | 0 |
| snapkv 12% w32 | 58 | 13 | 0 | 3 | 39 | 3 |
| snapkv 25% w32 | 25 | 0 | 0 | 6 | 15 | 4 |
| snapkv 50% w32 | 11 | 0 | 0 | 6 | 2 | 3 |
| window 12% sink4 | 97 | 97 | 0 | 0 | 0 | 0 |
| window 25% sink0 | 119 | 96 | 18 | 0 | 1 | 4 |
| window 25% sink4 | 96 | 96 | 0 | 0 | 0 | 0 |
| window 50% sink4 | 55 | 54 | 0 | 1 | 0 | 0 |

![Accuracy against memory](accuracy_vs_memory.png)

![Accuracy by depth](accuracy_by_depth.png)

## Tuning (validation tasks)

| Method kind | Setting | Validation accuracy | Chosen |
| --- | --- | --- | --- |
| window | window 25% sink4 | 20.0% | yes |
| window | window 25% sink16 | 20.0% |  |
| heavy_hitter | heavy-hitter 25% sink4 recent0.25 | 0.0% |  |
| heavy_hitter | heavy-hitter 25% sink4 recent0.50 | 20.0% | yes |
| heavy_hitter | heavy-hitter 25% sink4 recent0.75 | 20.0% |  |
| quantized | int4 g32 r32 | 21.7% | yes |
| quantized | int4 g64 r32 | 16.7% |  |

## Real-text haystack (WikiText-103)

| Method | Tasks | Accuracy [95% CI] | Peak cache vs full | Cache while answering vs full | Peak cache (MB) | Needle kept | TTFT (s) | ms/token | p vs full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | 20 | 100.0% [100.0%, 100.0%] | 100.0% | 100.0% | 48.9 | 100.0% | 0.75 | 37.0 |  |
| heavy-hitter 25% sink4 recent0.50 | 20 | 25.0% [10.0%, 45.0%] | 37.4% | 37.4% | 18.3 | 34.4% | 0.68 | 42.2 | 6.1e-05 |
| int4 g32 r32 keys-per-channel | 20 | 100.0% [100.0%, 100.0%] | 17.7% | 17.5% | 8.7 | 100.0% | 0.93 | 51.4 | 1 |
| int4 g32 r32 | 20 | 25.0% [5.0%, 45.0%] | 16.9% | 16.9% | 8.3 | 100.0% | 0.82 | 65.7 | 6.1e-05 |
| snapkv 25% w32 | 20 | 100.0% [100.0%, 100.0%] | 99.8% | 25.2% | 48.8 | 78.3% | 0.98 | 37.9 | 1 |
| window 25% sink4 | 20 | 20.0% [5.0%, 40.0%] | 37.2% | 37.2% | 18.2 | 20.0% | 0.67 | 39.9 | 3.05e-05 |

| Method | Errors | needle evicted | no number in the answer | gave a distractor's number | digits corrupted | needle kept, wrong answer |
| --- | --- | --- | --- | --- | --- | --- |
| full | 0 | 0 | 0 | 0 | 0 | 0 |
| heavy-hitter 25% sink4 recent0.50 | 15 | 15 | 0 | 0 | 0 | 0 |
| int4 g32 r32 keys-per-channel | 0 | 0 | 0 | 0 | 0 | 0 |
| int4 g32 r32 | 15 | 0 | 13 | 0 | 1 | 1 |
| snapkv 25% w32 | 0 | 0 | 0 | 0 | 0 | 0 |
| window 25% sink4 | 16 | 16 | 0 | 0 | 0 | 0 |

## Perplexity on text read in chunks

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

## vLLM reference (same model and GPU)

| KV cache dtype | GPU | Accuracy | p vs our full cache | Throughput (tokens/s, batched) | TTFT (s, median) | ms/token (median) |
| --- | --- | --- | --- | --- | --- | --- |
| auto | Tesla T4 | 91.7% | 1 | 10 | 0.024 | 6.8 |
