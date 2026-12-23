# Fine-tuning Qwen4-35B-A3B on a DGX Spark: answer like you already thought

Supervised fine-tuning of the 56B-parameter Qwen4 on one DGX Spark, as **one Flyte run**:
it writes its own training data, scores the base model, trains (LoRA or full fine-tune),
redeploys vLLM serving the result, evaluates it, and opens a chat UI on it.

## The idea: self-distillation into "off"

Qwen4 thinks before it answers, and after thinking it writes a clean, structured solution.
With `reasoning_effort="off"` it skips the thinking and starts writing straight away, which
on hard problems tends to ramble and go wrong. One example from this box, a level-5
counting problem:

| | tokens | answer |
| --- | --- | --- |
| off | 1,892 rambling | 576 ✗ |
| low | 4,189 thinking, then a ~400-token writeup | 738 ✓ |

So the training data is the model's own **post-thinking writeups**: the served model solves
MATH train problems at `low` effort, the ones with the right boxed answer are kept, and the
student is trained to produce that writeup **with thinking off**. The thinking itself is
thrown away. Same weights, no thinking tokens at inference.

The benchmark in `../serve` sets the bar: on MATH-500 level 5, off scores 72.5% and low 87.5%.

## Fine-tune and deploy

Prerequisites, once (see `../README.md`): the `qwen4` Flyte project, the checkpoint in the
devbox cache (`flyte run ../serve/fetch_weights.py fetch_weights`) and the base vLLM app
(`python ../serve/vllm_server.py`), which the first steps use to write the data.

```bash
python run.py --smoke              # 40 prompts, 4 steps, 12 eval problems: every stage, ~45 min
python run.py                      # LoRA, the real thing (~3 h)
python run.py --method fft         # full fine-tune; reuses the LoRA run's data and baseline
python run.py --task emotion       # emotion classification: where fine-tuning clearly wins (~45 min)
```

`run.py` only launches the run and prints its URL (it is `flyte run pipeline.py finetune
--method lora`); close the terminal and the run carries on. Every knob is a pipeline input:
`--n_prompts`, `--epochs`, `--lr` (0 = the method's default), `--lora_r`, `--max_steps`,
`--eval_n`.

When it finishes, the result is already deployed:

| method | served by vLLM (`qwen4-vllm` app) | chat app (`qwen4-sft-chat`) |
| --- | --- | --- |
| `lora` | `qwen4-35b-a3b` (base) **and** `qwen4-35b-a3b-sft` (base + adapter), one process | base and fine-tuned side by side |
| `fft` | `qwen4-35b-a3b-fft` only (one GPU holds one 60 GB model) | the fine-tuned model |

Query it like any OpenAI endpoint, picking the model by name:

```python
from openai import OpenAI
client = OpenAI(base_url="http://qwen4-vllm-qwen4-development.localhost:30081/v1", api_key="x")
client.chat.completions.create(
    model="qwen4-35b-a3b-sft",
    messages=[{"role": "user", "content": "What is the sum of the divisors of 36? Put the answer in \\boxed{}."}],
    extra_body={"chat_template_kwargs": {"reasoning_effort": "off"}},
)
```

To serve something else later: `python serve_adapter.py <finetune-run>` re-serves an older
LoRA adapter, and `python ../serve/vllm_server.py` puts the plain base model back (needed
after an `fft` run for `../agent` and `../serve/chat_app.py`).

## Pipeline: one Flyte run

```
finetune  (pipeline.py)
  generate_data   vLLM solves MATH train problems at effort=low, keeps the right ones   [CPU, cached]
  eval_base       MATH-500 held-out: base model, thinking off and low                     [CPU, cached]
  stop vLLM       one GPU: the server is deleted so the trainer can have it
  train           LoRA or full fine-tune on the FP8 base, prompt tokens masked             [GPU]
  deploy_model    redeploys vLLM from inside the run, serving what was just trained
  evaluate        the student, thinking off, on the same problems; the comparison report  [CPU]
  deploy_chat     Gradio chat app on the result
```

Each step is its own action with its own report: the teacher's solutions as cards, the
loss curve while it trains, then an accuracy-vs-tokens plot with the before/after answers to
the same problems. `generate_data` and `eval_base` are cached, so a second run with a
different method or learning rate goes straight to training.

The base model is scored **before** training, while it's still the thing being served. That
is what makes `fft` comparable: after it, the GPU holds only the fine-tuned model.

## The methods

Qwen4-35B-A3B is ~56B parameters. The official FP8 checkpoint (60.2 GB) is the only one that
fits this box, and it is FP8 exactly where the size is:

| part | dtype in the FP8 checkpoint | params |
| --- | --- | --- |
| routed experts (256 per layer, stored as 3D tensors) | FP8 | 33.0B |
| n-gram table (an embedding) | FP8 | 20.5B |
| attention, Gated DeltaNet, shared expert, routers, norms | BF16 | 1.8B |
| token embeddings, LM head | BF16 | 1.0B |
| vision tower, MTP head | BF16 | 0.5B |

### `lora` (default)

LoRA rank 16 on the BF16 projections (`LORA_TARGETS` in `config.py`: attention q/k/v/o,
DeltaNet in/out projections, shared-expert MLP): 19M trainable parameters, base frozen.

- peak 59 GiB, 3.5 s per 1,024-token step, ~80 MB adapter
- vLLM serves it **next to** the base from one process (fused MoE LoRA kernels), so the
  chat app can compare them on every message
- transformers 5.26 has backward passes through the frozen FP8 layers; the FP8 matmul
  kernels come from `kernels-community/finegrained-fp8` (Triton, JIT-compiles on sm_121)

### `fft`: full fine-tune of every weight that can train

Every BF16 language-model weight, 1.8B parameters, updated in full: all attention, Gated
DeltaNet, shared-expert and router weights. The FP8 experts and n-gram table stay frozen;
embeddings, LM head, MTP head and vision tower too.

- the optimizer steps **fp32 master copies** (BF16's 8 mantissa bits round a 1e-5-sized
  update to zero), with AdamW: +25 GB over LoRA, ~85 GiB peak, inside the pod's 100 GiB
- the result is a **full checkpoint**: the trained tensors are written back into the base
  shards (the untouched ones are hard-linked), uploaded (~60 GB), and served by vLLM in place
  of the base
- default lr 1e-5, ten times below LoRA's

Why not all 56B? Full fine-tuning needs the weights in a trainable precision plus gradients
plus two AdamW states: ~16 bytes per parameter, about 900 GB for this model. That's a
multi-node job. The BF16 slice is everything that can train on one Spark.

### Why there's no QLoRA option

QLoRA freezes the base in 4-bit NF4 (bitsandbytes) and trains LoRA adapters on top. It is
the usual answer to "the model doesn't fit", and for this model it makes things worse:

- **bitsandbytes only quantizes `nn.Linear` layers.** Qwen4's 256 experts per layer are
  stored as 3D tensors (`gate_up_proj`, `down_proj`) and the n-gram table is an embedding,
  so neither gets quantized. Starting from the BF16 checkpoint, 95% of the model would load
  in BF16: about 107 GB, against 59 GB for FP8 + LoRA.
- **The 4-bit checkpoint that exists can't train.** There is a community NVFP4 checkpoint
  (`RadixArk/Qwen4-35B-A3B-NVFP4`, 46.9 GB), but transformers' NVFP4 loader is
  inference-only (`is_trainable` is `False`); training through it would mean writing a
  backward pass for 4-bit grouped expert matmuls.
- **NF4 on what's left is a rounding error.** Quantizing just the 1.8B BF16 dense weights
  would save ~2.7 GB.

The `lora` option already is QLoRA's idea: a frozen quantized base plus LoRA adapters, with
an 8-bit FP8 base instead of a 4-bit one, because FP8 is what Qwen ships and what both
transformers (training) and vLLM (serving) run natively.

## How the deploy works from inside a run

`deploy_model` and `deploy_chat` are ordinary tasks that call `flyte.serve` in-cluster
(after `flyte.init_in_cluster`). Three things make that work:

- the trained `Dir` goes straight into the app as a parameter (`download=True`); Flyte's
  `fserve` wrapper copies it to local disk before vLLM starts
- the app images are passed as registry URIs, since a pod can't build images. The chat
  server is baked into its image by content (`chat_server.py`), and `deploy_chat` runs in
  that image, so `flyte run` builds it when the pipeline launches
- `copy_style="none"`: no code bundle. The control plane hands out signed upload URLs for
  `localhost:30002`, which a pod can't reach; neither app needs one

The vLLM cold start is ~9-10 min (load 1 min, compile and CUDA graphs ~7 min) against
Knative's ~12.7 min deadline, so `deploy_model` retries once if a busy box pushes it over.

## Results

Both full runs, LoRA r=16, on one Spark (2026-12-07/08).

### Emotion classification: fine-tuning works (`python run.py --task emotion`)

`dair-ai/emotion`, 4,000 training tweets, 500 steps (24 min), scored on all 2,000 test tweets
(run `rmwznmlb`, evaluation `rt8g9pbb`):

| | accuracy | macro F1 |
| --- | --- | --- |
| base, zero-shot | 58.1% | 0.48 |
| base, 12-shot (two examples per class in the prompt) | 57.6% | 0.51 |
| **LoRA, zero-shot** | **87.0%** | **0.82** |

The fine-tune fixed 634 tweets and broke 57. Every class improved; love stays the hardest
(F1 0.20 → 0.73, and 27% of love tweets are still called joy). The few-shot row is the point:
showing the model this dataset's conventions doesn't help, training on them does. For
reference, a fine-tuned ModernBERT gets ~93% on the same data (`workshops`,
`bert-fine-tuning-emotion`).

### MATH self-distillation into "off": shorter, but worse (`python run.py`)

624 of 800 teacher answers kept, 77 steps, scored on 250 MATH-500 problems (run `rw68s8zb`):

| | accuracy | mean tokens | level 5 (75) |
| --- | --- | --- | --- |
| base, thinking off | 82.4% | 592 | 71% |
| base, thinking low (teacher) | 82.0% | 562 | 79% |
| LoRA student, thinking off | 74.0% | 318 | 59% |

The student learned the teacher's format (answers 46% shorter) but not its accuracy: it fixed
10 problems and broke 31, mostly hard ones. Two reasons, both visible in the report: on this
sample, thinking at low effort is no better than no thinking at all (82.0% vs 82.4%) except at
level 5, so there was little to distill; and the teacher's write-ups are summaries of a search
the student never does, so copying them without the thinking skips the work.

### What made the runs reliable

- **Pin the checkpoint.** Qwen re-uploaded three weight shards on 2026-12-07; every load now
  uses the commit in `config.py` (`BASE_REVISION`).
- **Cold start vs Knative's 600 s deadline.** A LoRA app captures CUDA graphs twice; with
  `--max-num-seqs 32` and `--language-model-only` it starts in 386-527 s. `deploy_model`
  trusts `/health`, not `flyte.serve`'s first "failed".
- **Micro-batches for short examples.** A forward pass costs ~1.6 s at any length, so the
  emotion run pads 8 examples into one (`micro_batch=8`): 2.9 s per step instead of 13.

