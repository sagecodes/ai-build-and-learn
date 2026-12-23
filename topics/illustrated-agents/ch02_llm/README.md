# Chapter 2: the brain, opened up

**Run:** `flyte run pipeline.py ch02_llm`  ·  locally `python -m ch02_llm.inside`

## The idea

Every other chapter treats the LLM as text in, text out. This one loads a small open base model (**Qwen3-0.6B-Base**, 28 layers) on CPU and looks inside, in the order the chapter builds it up:

1. **tokenization**: six kinds of text (English, code, numbers, Japanese, emoji, a URL) and how many characters each token covers
2. **one token at a time**: a greedy generation with the top-6 candidates at every step, each token shaded by the model's confidence
3. **sampling**: the most uncertain step's distribution at four temperatures, the top-p 0.9 nucleus at each, and 8 samples on an open prompt vs a factual one
4. **attention**: where the last position looks when answering "the coin is in the ___", at three layers and as a heatmap over all 28
5. **the logit lens**: each layer's hidden state pushed through the output head, to watch the answer form
6. **the KV cache**: time per token with and without it, measured

## What the report shows

- token chips, a scrubbable top-6 candidate chart per step, and temperature panels side by side
- attention as token shading and as a layer-by-token heatmap; the logit-lens curve for each box colour
- the KV-cache timing curve; every "what to notice" sentence comes from those measurements

## Results

Qwen3-0.6B-Base on the pod's CPU (run `rkvq8pq7t6bfbh7t298j`):

- **Tokens:** English packs 4.2 characters per token, numbers only 1.1. The same idea costs very different amounts depending on how it is written.
- **Generation:** only 6 of 24 greedy tokens had a single candidate above 50%; the rest were real forks, which is where two runs of the same agent diverge.
- **Temperature:** on the most uncertain step the top token goes from 20% at T = 0.3 to 2% at T = 1.5, and top-p 0.9 keeps 10 vs 2,445 tokens. Eight samples of a story start with 2 different words at T = 0.3 and 7 at T = 1.5; a factual prompt ("The capital of France is") gives 1 and 5.
- **Logit lens:** the right answer first leads (above 30%) at layer 26 of 28: it is computed late, not looked up.
- **KV cache:** by the end of a 96-token run each token took 1,318 ms without a cache and 386 ms with one.
