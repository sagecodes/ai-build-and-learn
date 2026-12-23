"""The language-model plumbing every chapter shares, written out in plain torch so nothing
is hidden behind a trainer library:

  guard()          - cap this process's share of the GPU (see below), once per process
  load()           - a causal LM for training (fp32 weights, bf16 compute) or sampling (bf16)
  chat()           - one prompt rendered with the model's chat template
  sample()         - batched sampling: prompts in, completions (text and token ids) out
  pad_batch()      - prompt + completion ids glued into one padded batch, with a mask
                     that is 1 only on the completion's tokens
  token_logprobs() - log pi(token | everything before it), for every token of a batch
  RewardModel      - a public reward model (Skywork-Reward-V2) as a scorer

GB10 note: the GPU allocates from the same 119.7 GiB the OS lives in, so an oversized
allocation does not raise OutOfMemoryError, it hangs the machine. guard() caps this
process so PyTorch raises a normal OOM first.
"""

from __future__ import annotations

import gc
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

BASE = "Qwen/Qwen2.5-0.5B"  # pretrained only (it has still seen chat data, see ch04)
INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"  # the starting policy for most chapters
GOLD_RM = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"  # a public reward model, used as a scorer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_guarded = False


def guard(fraction: float = 0.6) -> None:
    """Free what earlier models left behind, then cap this process's GPU share."""
    global _guarded
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        if not _guarded:
            torch.cuda.set_per_process_memory_fraction(float(os.environ.get("RLHF_GPU_FRACTION", fraction)))
            _guarded = True


def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)


def tokenizer(name: str = INSTRUCT):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"  # sampling appends on the right, so prompts pad on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load(name: str = INSTRUCT, train: bool = False):
    """train=True keeps fp32 master weights (tiny RL learning rates vanish in bf16) and the
    forward pass runs under bf16 autocast; train=False loads bf16 for sampling/scoring."""
    guard()
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32 if train else torch.bfloat16)
    model.to(DEVICE)
    model.train(train)
    if not train:
        model.requires_grad_(False)
    return model


def chat(tok, user: str, system: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@dataclass
class Sample:
    prompt: str
    prompt_ids: list[int]
    ids: list[int]  # the completion's tokens, including the stop token if it stopped
    text: str
    finished: bool  # stopped on its own, rather than hitting max_new_tokens


@torch.no_grad()
def sample(model, tok, prompts: list[str], n: int = 1, max_new_tokens: int = 256,
           temperature: float = 1.0, top_p: float = 1.0, batch_size: int = 64,
           stop_ids: list[int] | None = None) -> list[list[Sample]]:
    """n completions for each prompt. Returns one list of n Samples per prompt."""
    was_training = model.training
    model.eval()
    stops = stop_ids or [tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|im_end|>")]
                                              if "<|im_end|>" in tok.get_vocab() else [])
    flat = [p for p in prompts for _ in range(n)]
    out: list[Sample] = []
    for i in range(0, len(flat), batch_size):
        chunk = flat[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                 temperature=temperature if temperature > 0 else None,
                                 top_p=top_p, top_k=0, eos_token_id=stops, pad_token_id=tok.pad_token_id)
        width = enc["input_ids"].shape[1]
        for j, p in enumerate(chunk):
            p_ids = enc["input_ids"][j][enc["attention_mask"][j].bool()].tolist()
            c = gen[j, width:].tolist()
            finished = False
            for k, t in enumerate(c):
                if t in stops:
                    c, finished = c[:k + 1], True
                    break
            while c and c[-1] == tok.pad_token_id and not finished:
                c.pop()
            out.append(Sample(p, p_ids, c, tok.decode(c, skip_special_tokens=True), finished))
    model.train(was_training)
    return [out[i * n:(i + 1) * n] for i in range(len(prompts))]


def pad_batch(pairs: list[tuple], pad_id: int):
    """[(prompt_ids, completion_ids), ...] -> input_ids, attention_mask, completion_mask.

    Right-padded (training does not care which side, and right padding keeps position ids
    simple). completion_mask[b, t] = 1 where token t of row b is a completion token, i.e.
    exactly the tokens a post-training loss is allowed to touch. An entry may carry a third
    element, a 0/1 mask over its completion, to exclude some completion tokens too (tool
    output, chapter 13)."""
    L = max(len(x[0]) + len(x[1]) for x in pairs)
    ids = torch.full((len(pairs), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(pairs), L), dtype=torch.long)
    cmask = torch.zeros((len(pairs), L), dtype=torch.float32)
    for b, x in enumerate(pairs):
        p, c = x[0], x[1]
        n = len(p) + len(c)
        ids[b, :n] = torch.tensor(p + c)
        attn[b, :n] = 1
        cmask[b, len(p):n] = torch.tensor(x[2], dtype=torch.float32) if len(x) > 2 else 1
    return ids.to(DEVICE), attn.to(DEVICE), cmask.to(DEVICE)


def token_logprobs(model, ids, attn, chunk: int = 8, temperature: float = 1.0):
    """logp[b, t] = log pi(ids[b, t] | ids[b, :t]); logp[:, 0] = 0 (nothing predicts the
    first token). Same shape as ids, so it lines up with pad_batch's completion_mask.

    The vocabulary is 151k wide, so the full fp32 log-softmax of a batch is gigabytes;
    computing it a few rows at a time keeps the peak small. Gradients flow if enabled.

    `temperature` divides the logits first, so the log-probs belong to the same tempered
    distribution the samples were drawn from (RL's importance ratios need that)."""
    rows = []
    for i in range(0, ids.shape[0], chunk):
        x, a = ids[i:i + chunk], attn[i:i + chunk]
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            logits = model(input_ids=x, attention_mask=a).logits[:, :-1]
        lp = torch.gather(F.log_softmax(logits.float() / temperature, dim=-1), 2, x[:, 1:, None]).squeeze(2)
        rows.append(F.pad(lp, (1, 0)))
    return torch.cat(rows)


def sft_loss(model, ids, attn, cmask, chunk: int = 8):
    """Instruction tuning's loss: the average negative log-likelihood of the completion
    tokens only. The prompt is context, not something to imitate, so the mask zeroes it."""
    lp = token_logprobs(model, ids, attn, chunk)
    return -(lp * cmask).sum() / cmask.sum().clamp(min=1)


def token_entropy(model, ids, attn, chunk: int = 8):
    """Entropy (nats) of the model's next-token distribution at every position, shifted the
    same way as token_logprobs. No gradients: this is for looking, not training."""
    rows = []
    with torch.no_grad():
        for i in range(0, ids.shape[0], chunk):
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                logits = model(input_ids=ids[i:i + chunk], attention_mask=attn[i:i + chunk]).logits[:, :-1]
            lp = F.log_softmax(logits.float(), dim=-1)
            rows.append(F.pad(-(lp.exp() * lp).sum(-1), (1, 0)))
    return torch.cat(rows)


def decode_tokens(tok, ids: list[int]) -> list[str]:
    """Each token as the text it adds, so a token heat-strip reads like the sentence."""
    return [tok.decode([t]) for t in ids]


def cosine_lr(step: int, total: int, warmup: int = 10) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


class RewardModel:
    """A public Bradley-Terry reward model: (prompt, response) -> one number, higher is
    better. Skywork-Reward-V2 tops the open RewardBench lists at every size; the 0.6B one
    scores a batch of 64 responses in about a second here."""

    def __init__(self, name: str = GOLD_RM):
        guard()
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "right"
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, dtype=torch.bfloat16, num_labels=1).to(DEVICE).eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def score(self, prompts: list[str], responses: list[str], batch_size: int = 32,
              max_len: int = 2048) -> list[float]:
        texts = [self.tok.apply_chat_template(
            [{"role": "user", "content": p}, {"role": "assistant", "content": r}], tokenize=False)
            for p, r in zip(prompts, responses)]
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                           max_length=max_len, add_special_tokens=False).to(DEVICE)
            out += self.model(**enc).logits[:, 0].float().tolist()
        return out
