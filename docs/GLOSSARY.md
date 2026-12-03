# Glossary

| Term | Meaning in this project |
| --- | --- |
| Token | A piece of text the model reads (a word, part of a word, a digit). |
| Query, key, value | Vectors each layer computes per token. A token's query is compared with earlier tokens' keys (attention); the scores mix their values. |
| KV cache | The stored keys and values of every token read so far, per layer. |
| Attention weights | How much one token looks at each earlier token; they sum to 1. |
| Prefill | Reading the prompt. Done in chunks here; the cache may evict after each chunk. |
| Decoding | Producing the answer one token at a time. |
| Budget | How many tokens an eviction cache may keep, as a share of the prompt length. |
| Attention sink | The first few tokens, which receive a lot of attention whatever they say; dropping them hurts. |
| Sliding window | Keep the sinks and the most recent tokens; drop the middle. |
| Heavy hitter | A token that has received a lot of attention so far; attention-guided eviction keeps these. |
| Quantization | Storing numbers with fewer bits (8 or 4) and a scale and minimum per group of numbers. |
| Group size | How many numbers share one scale and minimum when quantizing. |
| Residual | The newest tokens a quantized cache keeps exact. |
| Needle | The sentence holding the answer. |
| Haystack | The filler text around the needle. |
| Depth | Where the needle sits: 0 = start of the document, 1 = end. |
| Distractor | A sentence that looks like the needle but answers a different question. |
| Needle kept | Share of the needle's tokens still in the cache at the end, averaged over layers. |
| Peak cache | The largest the cache got at any moment of a run. |
| TTFT | Time to first token: reading the prompt plus producing the first answer token. |
| Perplexity | How surprised the model is by real text; lower is better. |
| Method | One way of handling the cache with its settings (a `MethodSpec`). |
| Stage | One part of an experiment: tune, test, real_text, perplexity. |
