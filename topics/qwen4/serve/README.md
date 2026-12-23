# Serving Qwen4-35B-A3B with vLLM on Flyte

Qwen4-35B-A3B (FP8) as an OpenAI-compatible vLLM app on the DGX Spark, a benchmark
report against it, and a Gradio chat app with the thinking dial.

| file | what it is |
| --- | --- |
| `fetch_weights.py` | `fetch_weights`: download the 60 GB checkpoint once into the devbox's shared HF cache (with a kill-and-resume watchdog for stalled downloads and a disk-space guard). `stage_weights`: upload that cached copy to the object store for the app |
| `vllm_server.py` | the vLLM app: FP8 weights, MTP speculative decoding, the `qwen4` reasoning and tool-call parsers, prefix caching |
| `bench.py` | a Flyte report: what each `reasoning_effort` buys on hard math, throughput vs concurrency, MTP acceptance |
| `chat_app.py` | Gradio chat: effort dial, thinking in its own collapsible panel, image input, optional side-by-side models |
| `config.py` | checkpoints, sampling defaults, images, the shared-cache pod template |

## Run it

```bash
flyte run fetch_weights.py fetch_weights   # once: 60 GB into the devbox cache
python vllm_server.py                      # stage to the object store (cached) + deploy, ~10 min cold start
flyte run bench.py bench                   # the benchmark report
python chat_app.py                         # the chat UI
```

Endpoints once it's up:

- in-cluster: `http://qwen4-vllm-qwen4-development.flyte.svc.cluster.local/v1`
- from the devbox host: `http://qwen4-vllm-qwen4-development.localhost:30081/v1`
- model name: `qwen4-35b-a3b`

Thinking is controlled per request with `extra_body={"chat_template_kwargs": {"reasoning_effort": "off" | "low" | "high" | "xhigh"}}`;
the thinking comes back in `reasoning_content`, separate from the answer.

## What the benchmark found (DGX Spark, FP8, MTP on)

Effort ladder, 40 MATH-500 level-5 problems:

| reasoning_effort | accuracy | mean tokens |
| --- | --- | --- |
| off | 72.5% | 946 |
| low | 87.5% | 1,355 |
| high | 90.0% | 1,587 |
| xhigh | 90.0% | 1,921 |

`low` buys most of the accuracy; past `high` the extra thinking stops paying on this set.

Throughput (512-token generations):

| concurrent requests | aggregate tok/s | per stream tok/s | TTFT p50 |
| --- | --- | --- | --- |
| 1 | 32 | 33 | 217 ms |
| 4 | 83 | 21 | 178 ms |
| 16 | 190 | 12 | 544 ms |
| 64 | 269 | 9 | 885 ms |

For comparison, plain transformers `generate` on the same box does 17.6 tok/s single stream.
For the MTP A/B, deploy a second app without it and point the benchmark at it:

```bash
QWEN4_MTP=0 python vllm_server.py
flyte run bench.py bench --app qwen4-vllm-nomtp --label no-MTP
```

## Why the server is configured the way it is

Every flag in `vllm_server.py` is there because the default failed on this box:

- **Weights from the object store, copied then loaded.** Knative apps can't mount the
  devbox's HF cache (hostPath volumes are rejected), so `stage_weights` hard-links the cached
  snapshot files and uploads them (~2 min, no second Hugging Face download). The Flyte vLLM
  plugin's streaming loader hung silently on this vLLM build, and its `stream_model=False`
  path is broken in flyteplugins-vllm 2.2.1, so `with_weights()` keeps the streaming wiring
  but has the loader copy every file to local disk first. Loading then takes 35 s.
- **`--max-num-seqs 64`.** Knative kills an app that isn't ready within ~12.7 minutes. With
  MTP, CUDA-graph capture for the default 256 sequences took the cold start right to that
  edge; 64 brings it to ~9.5 min.
- **`--speculative-config.method mtp` (dotted keys).** The plugin shell-splits `extra_args`,
  which strips the quotes out of a JSON value.
- **`--trust-remote-code`.** The repo's tokenizer (tiktoken) and VL processor are repo code.
- **The version-guard patch in the image.** The day-0 build reports itself as `0.1.devNNNNN`,
  which the plugin rejects as older than 0.11.
- **`--gpu-memory-utilization 0.75`.** The GPU shares one 119.7 GiB pool with the OS; 0.85
  leaves no margin. vLLM keeps the 20.5B n-gram table in CPU memory, so the model takes only
  37 GiB on the GPU and the KV cache gets ~15 GiB (3.3 full 131k-token contexts).

If `flyte serve` prints "failed!" right away, it is usually a stale revision: run
`flyte delete app qwen4-vllm` and deploy again.
