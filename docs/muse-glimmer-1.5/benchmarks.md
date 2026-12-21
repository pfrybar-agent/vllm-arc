# Muse Glimmer 1.5 benchmark summary

These are earlier single-card measurements on an Intel Arc Pro B65 (32 GB). They informed the [recommended settings](README.md). They predate this packaged image and its parser backport. The benchmark runs used greedy decoding. The Compose example uses sampling and medium reasoning effort.

## Answer quality

Q11 used 300 paired prompts, low reasoning effort, no speculation and no prefix reuse. Programming tasks included automated tests. Tool calls were scored without execution.

| Engine and target weights | Overall | Coding and debugging | JSON | Tool calls |
|---|---:|---:|---:|---:|
| Intel vLLM, runtime INT4 | 286/300 | 79/80 | 17/30 | 30/30 |
| Custom vLLM, Meta QAD INT4 | 290/300 | 79/80 | 24/30 | 30/30 |
| llama.cpp SYCL, Meta QAD INT4, FP16 KV | 290/300 | 79/80 | 25/30 | 30/30 |

The overall gap was inconclusive. For Intel versus custom vLLM, the family bootstrap 95% interval was −5.2 to +1.6 percentage points. The largest difference was in JSON data transformations, including retaining the last value and sorting. Check the actual values as well as JSON syntax. The custom QAD loader is outside this project.

## Prefix caching and concurrency

With seven draft tokens and a 1536-token batch budget, Q12B measured the first request after changing the end of a long prompt. The retention interval made a large difference.

| Prefix retention | 8K first token | 32K first token | 50,000 first token |
|---|---:|---:|---:|
| Original default | 6.10 s | 25.87 s | 41.08 s |
| 4096 | 3.11 s | 3.49 s | 0.85 s |
| 2048 | 0.56 s | 0.64 s | 0.85 s |

With retention 2048 and a 1024-token budget, these were median aggregate output tokens per second including queuing and prefill. Each client had an 8192-token prompt and generated 256 tokens. Each cell used three waves with at least 80% prompt reuse for every client.

| Draft tokens | 1 client | 3 clients | 5 clients |
|---|---:|---:|---:|
| Off | 29.8 | 78.8 | 118.8 |
| 3 | 54.7 | 108.9 | 140.7 |
| 7 | 54.2 | 107.8 | 137.3 |

The 1024-token budget kept all six mixed waves eligible, compared with five of six at 1536. The median worst warm time to first token still reached 15.04 seconds with a large cold request. This was a partial sweep. Long-context concurrency and operating at the new sampling defaults need separate measurements.
