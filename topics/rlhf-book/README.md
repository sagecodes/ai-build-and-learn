# The RLHF book: one learning project per chapter

These are my own learning projects, inspired by the concepts in each chapter of *Reinforcement Learning from Human Feedback* by Nathan Lambert. Building something I can run, watch and poke at is how I make an idea stick, so each chapter's core idea gets turned into a small project here.

**This is not a replacement for the book, not even close.** The book is where the real explanations live: the derivations, the history, the recipes the labs actually use, and the why behind every choice. These projects only make sense next to it, and it is free to read online:

👉 **[rlhfbook.com](https://rlhfbook.com)**

RLHF (reinforcement learning from human feedback) is the set of post-training techniques that turn a pretrained language model, which only continues text, into an assistant: instruction tuning, reward models, RL against those reward models, and the direct-alignment methods that skip the RL. Every chapter that has a technique in it gets a folder with a small project and a README covering the idea I took from the chapter and how the code implements it. Acronyms are spelled out in the [glossary](#glossary).

Everything runs on one small model, **Qwen2.5-0.5B** (base and Instruct), with small public reward models as scorers, so every chapter trains for real in tens of minutes on one GPU. The training loops are written out in plain PyTorch, no trainer library, so nothing is hidden: [`lm.py`](lm.py) is sampling and per-token log-probs, [`rl.py`](rl.py) is the whole policy-gradient loop. Every chapter runs as a Flyte task on the devbox, and its report shows the mechanism, not just the score: text drawn **token by token**, each token shaded by the number that matters there (its loss, its share of the reward, its advantage, how far the update moved it), plus the same prompts answered at checkpoints as training goes on.

## Chapter map

| Ch | Book chapter | Project | Status |
|---|---|---|---|
| 1-3 | Introduction, history, training overview | concepts only | n/a |
| 4 | Instruction fine-tuning | [ch04_sft](ch04_sft): teach a base model a chat template it has never seen; watch it learn to stop; how many examples it takes | ✅ |
| 5 | Reward modeling | [ch05_reward_model](ch05_reward_model): a Bradley–Terry RM from scratch, outcome vs process RMs on planted mistakes, LLM-as-a-judge position bias | ✅ |
| 6 | Reinforcement learning | [ch06_policy_gradient](ch06_policy_gradient): REINFORCE, RLOO, GRPO, PPO against a reward model; one update, token by token | ✅ |
| 7 | Reasoning and inference-time scaling | [ch07_rlvr](ch07_rlvr): GRPO with a verifiable reward on grade-school maths; zero-signal groups; pass@k before and after | ✅ |
| 8 | Direct alignment algorithms | [ch08_dpo](ch08_dpo): DPO's implicit reward, both log-probs falling, the β dial, offline vs online pairs | ✅ |
| 9 | Rejection sampling | [ch09_rejection_sampling](ch09_rejection_sampling): best-of-N and its closed-form KL; rejection-sampling fine-tuning against a random-pick control | ✅ |
| 10-11 | The nature of preferences, preference data | concepts, plus the judge-bias and length-bias measurements in chapter 5 | n/a |
| 12 | Synthetic data | [ch12_distillation](ch12_distillation): off-policy vs on-policy distillation from a 1.5B teacher, the teacher's per-token disagreement | ✅ |
| 13 | Tool use and function calling | [ch13_tool_use](ch13_tool_use): a calculator the model learns to call (and when), generation that pauses for the tool, tool output masked from the loss | ✅ |
| 14 | Over-optimization | [ch14_overoptimization](ch14_overoptimization): a 4B "gold" RM plays the humans; proxy reward up, gold reward down, against √KL | ✅ |
| 15 | Regularization | [ch15_regularization](ch15_regularization): the KL penalty as a dial, where the KL is spent, k1 vs k3 estimators | ✅ |
| 16 | Evaluation | [ch16_evaluation](ch16_evaluation): six ways to score the same answers; a contamination probe | ✅ |
| 17 | Character and products | concepts only | n/a |

## Reading along with the book

- **Read the chapter first, then open its report.** Each report is built to answer "did the mechanism do what the chapter says?", and the most interesting parts are where it didn't go as expected:
  - **Chapter 7:** accuracy climbs for 30 steps, then gives almost all of it back as the entropy collapses.
  - **Chapter 12:** on-policy distillation jumps fast, then falls back while its loss keeps falling.
  - **Chapter 14:** the policy finds a reward hack you can read in the text ("I'm sorry, but you have…" on every prompt).
  - **Chapter 15:** with no KL penalty, β = 0's gold reward swings from −0.07σ to +0.43σ between runs.
- **Watch the ± numbers.** Every "what to notice" sentence is generated from the run's own data. Where a report says "inside the noise" instead of "a real gap", the run could not tell the two apart, and several of the book's effects only show up clearly with more data or more seeds. The READMEs for chapters 8, 9, 14 and 15 compare more than one run, so you can see how much the numbers move between runs.
- **Change a setting and rerun.** Every chapter's settings are script flags, so testing a claim from the book is one command:

  ```bash
  flyte run pipeline.py ch15_regularization --args "--betas 0,0.05,1.0"
  flyte run pipeline.py ch09_rejection_sampling --args "--rs-lr 1e-6 --rs-temperature 1.0"   # the settings that failed
  ```

## Glossary

**Acronyms**

| Term | Stands for | Meaning |
|---|---|---|
| RLHF | reinforcement learning from human feedback | post-training a model with RL against a reward learned from human preferences |
| SFT | supervised fine-tuning | training on example conversations with the ordinary next-token loss; also called instruction tuning ([ch 4](ch04_sft)) |
| RM | reward model | a language model with a one-number head that scores an answer ([ch 5](ch05_reward_model)) |
| BT | Bradley–Terry | the preference model behind most RMs: P(A beats B) = σ(r(A) − r(B)) |
| ORM, PRM | outcome reward model, process reward model | an RM that judges the final answer vs one that judges every step ([ch 5](ch05_reward_model)) |
| RL | reinforcement learning | learning from trial, error and a reward |
| REINFORCE | (a name, not really an acronym) | the original policy-gradient algorithm: make actions more likely in proportion to their reward minus a baseline ([ch 6](ch06_policy_gradient)) |
| RLOO | REINFORCE leave-one-out | REINFORCE whose baseline is the average reward of the other samples for the same prompt |
| GRPO | group relative policy optimization | RLOO-like, but advantages are divided by the group's standard deviation; DeepSeek's algorithm |
| PPO | proximal policy optimization | policy gradient with a clipped update and a learned value model (the critic) |
| GAE | generalized advantage estimation | PPO's per-token advantage: a λ-blend of TD errors from the critic |
| KL | Kullback–Leibler divergence | how far one distribution is from another, in nats; the leash between the policy and its starting point |
| RLVR | reinforcement learning with verifiable rewards | RL where the reward is a checker (is the answer right?) instead of a reward model ([ch 7](ch07_rlvr)) |
| DPO | direct preference optimization | trains the policy on preference pairs directly, no reward model and no RL ([ch 8](ch08_dpo)) |
| DAA | direct alignment algorithm | the family DPO belongs to |
| BoN | best-of-N | sample N answers, keep the one the reward model likes best ([ch 9](ch09_rejection_sampling)) |
| LLM | large language model | |
| MCP | Model Context Protocol | a standard for exposing tools to a model ([ch 13](ch13_tool_use)) |
| GSM8K | grade school math 8K | 8,500 maths word problems with numeric answers |
| ARC | AI2 Reasoning Challenge | grade-school science multiple-choice questions ([ch 16](ch16_evaluation)) |

**Symbols**

| Symbol | Meaning |
|---|---|
| π, π_θ | the policy: the language model being trained |
| π_ref | the reference: a frozen copy of the model before this stage of training |
| r(x, y) | the reward model's score for answer y to prompt x |
| σ | the sigmoid, 1 / (1 + e^−x): turns a reward margin into a probability |
| β (beta) | the KL coefficient: how much each nat of drift from π_ref costs (RL), or how much a log-ratio counts as reward (DPO) |
| A | advantage: how much better than expected an answer (or token) turned out |
| log π(y) | log-probability of a whole answer: the sum of its tokens' log-probs |
| nats | units of log-probability or KL (natural log); 1 nat ≈ a factor of 2.7 |
| σ (in chapters 14-15) | also used as "standard deviations of the starting model's rewards", the shared scale for two reward models |

## Setup

What you need:

| | |
|---|---|
| GPU | one NVIDIA GPU with ~40 GB free (built on a DGX Spark, GB10). Each chapter asks for one GPU |
| Python | 3.11 |
| [`uv`](https://docs.astral.sh/uv/) | for the venv |
| Docker | for the Flyte devbox |
| `flyte` | 2.2.1, from `requirements.txt` |
| disk | ~25 GB of model downloads, cached once and shared between pods (see `config.py`) |

```bash
cd ai-build-and-learn/topics/rlhf-book
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
```

<details id="setup-devbox">
<summary><b>A Flyte devbox with a GPU (recommended)</b></summary>

```bash
flyte start devbox --gpu
flyte create config --endpoint dns:///localhost:30080 --insecure --builder local \
    -p flytesnacks -d development -o .flyte/config.yaml
flyte create secret HF_TOKEN          # a Hugging Face token; every model here is ungated
```

I use my own project (`rlhf`); `flytesnacks` works too. The image is pinned to `linux/arm64` and the devbox registry in `config.py`; on an x86 machine change `PLATFORM` to `("linux/amd64",)`.

```bash
flyte run pipeline.py ch04_sft                              # one chapter: the run is named after it
flyte run pipeline.py ch06_policy_gradient --args "--algos grpo,ppo --steps 30"   # with script flags
flyte run pipeline.py book                                  # every chapter, one after another, a tab each
```

Each report repaints while the chapter trains, so you can watch the curves fill in.

</details>

<details id="setup-local">
<summary><b>No devbox: the plain scripts</b></summary>

Each chapter is also a plain script; run it from this folder on a machine with a GPU and it prints its numbers:

```bash
python -m ch04_sft.sft --sizes ""
python -m ch13_tool_use.tools
```

</details>

## Layout

```
lm.py         loading (with the GB10 memory guard), chat templates, batched sampling,
              per-token log-probs, the masked SFT loss, a public reward model as a scorer
rl.py         the policy-gradient loop shared by chapters 6, 7, 14 and 15
report.py     report HTML: token heat-strips, chat cards, SVG line charts with hover, sliders
config.py     Flyte image + GPU task environment, with a shared Hugging Face cache
pipeline.py   Flyte tasks: one per chapter (`ch04_sft`, ...) and `book`
chNN_topic/   one folder per chapter: README.md + the project
```

The chapters build on each other the way the book does: chapter 8 trains on chapter 5's preference data, chapters 9 and 14 reuse chapter 5's reward-model trainer and chapter 6's prompts, chapter 12 grades with chapter 7's checker, and chapter 15 turns chapter 14's experiment into a dial.
