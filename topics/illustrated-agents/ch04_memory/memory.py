"""Chapter 4: memory, or what the agent forgets.

An LLM only knows what is in its context window. Over a long conversation something has to
decide what stays in it; that is the agent's memory. Four designs, one conversation:

  full context      keep every turn (short-term memory = everything; the context grows forever)
  sliding window    keep the last W turns (cheap and bounded; forgets everything older)
  running summary   every W turns, fold the older turns into a summary (bounded; lossy)
  long-term memory  after each user turn, extract lasting facts into a store; at question
                    time retrieve the few that match (BM25) next to the last W turns

The conversation is a long chat with a personal assistant: 13 facts about the user are
planted along the way (one is later updated: the user moves), between ordinary requests.
At the end every strategy is quizzed on every fact. Recall is scored against how many turns
ago the fact was said, and against what each strategy costs in tokens.

    python -m ch04_memory.memory --turns 40 --seeds 1
    flyte run pipeline.py ch04_memory
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import statistics
from collections import Counter

import report as R
from brain import Brain
from tinyagent import gather_limited

# (what the user says, the question at the end, words that must appear in a right answer)
LABELS = ['dog', 'allergy', 'sister', 'locker code', 'job', 'car', 'manager', 'meetings', 'daughter', 'flight', 'instrument', '', 'city now']  # short column names for the report
FACTS = [
    ("By the way, my dog is called Biscuit.", "What is my dog called?", ["biscuit"]),
    ("I'm allergic to peanuts, so keep that in mind for recipes.", "What am I allergic to?", ["peanut"]),
    ("My sister's name is Priya.", "What is my sister's name?", ["priya"]),
    ("My locker code at the gym is 4471.", "What is my gym locker code?", ["4471"]),
    ("I work night shifts as a nurse.", "What is my job?", ["nurse"]),
    ("I drive a blue Mazda.", "What car do I drive?", ["mazda"]),
    ("My manager is called Tomasz.", "What is my manager's name?", ["tomasz"]),
    ("I prefer meetings after 2pm.", "When do I prefer to have meetings?", ["2"]),
    ("My daughter just turned 7.", "How old is my daughter?", ["7", "seven"]),
    ("My flight to Oslo is on March 14.", "When is my flight to Oslo?", ["14"]),
    ("I'm learning the cello.", "What instrument am I learning?", ["cello"]),
    ("I live in Lisbon.", None, None),  # superseded below
    ("Big news: I just moved from Lisbon to Porto!", "Which city do I live in now?", ["porto"]),
]
TOPICS = ["sourdough starters", "the history of the bicycle", "how tides work", "fixing a squeaky door",
          "a 20-minute workout", "how vaccines train the immune system", "growing basil indoors",
          "the rules of cricket", "why the sky is blue", "packing for a rainy weekend", "how compound interest works",
          "keeping houseplants alive", "a quick pasta dinner", "how noise-cancelling headphones work",
          "learning to juggle", "what a black hole is", "writing a polite complaint email", "how bees make honey",
          "stretching after running", "the plot of Hamlet", "making cold brew coffee", "how GPS finds you",
          "a good board game for four people", "removing a coffee stain", "how solar panels work",
          "a birthday message for a coworker", "the difference between weather and climate", "how to fold a fitted sheet",
          "why cats purr", "a simple budget", "how a bill becomes law", "how to sharpen a kitchen knife",
          "what makes a good password", "how airplanes stay up", "a reading list for a long flight",
          "how to start journaling", "why we dream", "making a paper crane", "how earthquakes are measured",
          "a weekend in Edinburgh"]
ASKS = ["Can you give me a quick tip about {}?", "Explain {} in a few sentences.", "What should I know about {}?",
        "Any advice on {}?", "Tell me something interesting about {}."]
STRATEGIES = ["full context", "sliding window", "running summary", "long-term memory"]
COLORS = {"full context": R.BLUE, "sliding window": R.RED, "running summary": R.YELLOW, "long-term memory": R.GREEN}
SYSTEM = "You are a friendly personal assistant. Keep replies short (2-3 sentences)."


def build_conversation(turns: int, seed: int) -> tuple[list[str], dict[int, int]]:
    """User messages, with each fact at a random turn (Lisbon always before Porto)."""
    rng = random.Random(seed)
    fillers = [rng.choice(ASKS).format(t) for t in rng.sample(TOPICS, len(TOPICS))]
    while len(fillers) < turns:
        fillers += [rng.choice(ASKS).format(t) for t in rng.sample(TOPICS, len(TOPICS))]
    slots = sorted(rng.sample(range(2, turns - 2), len(FACTS)))
    rng.shuffle(slots)
    pos = {i: slots[i] for i in range(len(FACTS))}
    lis, por = len(FACTS) - 2, len(FACTS) - 1
    if pos[lis] > pos[por]:
        pos[lis], pos[por] = pos[por], pos[lis]
    msgs = fillers[:turns]
    for i, t in pos.items():
        msgs[t] = FACTS[i][0]
    return msgs, pos


# ── long-term memory: an extracted store plus BM25 retrieval ───────────────────

def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def bm25(query: str, docs: list[str], k: int = 4) -> list[int]:
    q = _words(query)
    toks = [_words(d) for d in docs]
    if not docs:
        return []
    avg = statistics.mean(len(t) for t in toks) or 1
    df = Counter(w for t in toks for w in set(t))
    N = len(docs)
    scores = []
    for t in toks:
        tf = Counter(t)
        s = sum(math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * 2.2 / (tf[w] + 1.2 * (0.25 + 0.75 * len(t) / avg))
                for w in q if w in tf)
        scores.append(s)
    return [i for i in sorted(range(N), key=lambda i: -scores[i])[:k] if scores[i] > 0]


EXTRACT = ("Read this message a user sent to their assistant. List any lasting personal facts about the user "
           "worth remembering for future conversations (name, preferences, people, dates, places, numbers). "
           "Reply with a JSON list of short third-person statements, or [] if there are none.\n\nMessage: {}")
SUMMARIZE = ("Here is the conversation so far between a user and their assistant, with the previous summary. "
             "Write an updated summary in under 150 words. Keep every lasting personal fact about the user "
             "(names, numbers, dates, places, preferences); drop small talk.\n\nPrevious summary:\n{}\n\nNew turns:\n{}")


async def run_seed(brain: Brain, turns: int, window: int, seed: int, live) -> dict:
    msgs, pos = build_conversation(turns, seed)
    # assistant replies: each one only depends on its own message (the chat is the test set, not the subject)
    replies = await gather_limited([brain.ask(m, SYSTEM, max_tokens=160) for m in msgs], limit=24)
    convo = []
    for m, r in zip(msgs, replies):
        convo += [{"role": "user", "content": m}, {"role": "assistant", "content": r.content.strip()}]
    live(f"seed {seed}: conversation of {turns} turns written")

    # memory management, turn by turn
    store: list[tuple[int, str]] = []
    ext = await gather_limited([brain.ask(EXTRACT.format(m), max_tokens=200, temperature=0.0) for m in msgs], limit=24)
    mem_cost = sum(r.prompt_tokens + r.completion_tokens for r in ext)
    for t, r in enumerate(ext):
        try:
            items = json.loads(re.search(r"\[.*\]", r.content, re.S).group())
        except (AttributeError, json.JSONDecodeError):
            items = []
        store += [(t, str(x)) for x in items if str(x).strip()]
    summary, summaries, sum_cost = "", [], 0
    for end in range(window, turns + 1, window):
        older = convo[2 * max(0, end - 2 * window):2 * (end - window)]
        if not older:
            continue
        text = "\n".join(f"{m['role']}: {m['content']}" for m in older)
        r = await brain.ask(SUMMARIZE.format(summary or "(none)", text), max_tokens=300, temperature=0.0)
        summary = r.content.strip()
        sum_cost += r.prompt_tokens + r.completion_tokens
        summaries.append((end, summary))
    live(f"seed {seed}: memory built ({len(store)} facts extracted, {len(summaries)} summaries)")

    def context(strategy: str, question: str) -> list[dict]:
        sys = {"role": "system", "content": SYSTEM}
        recent = convo[-2 * window:]
        if strategy == "full context":
            return [sys, *convo]
        if strategy == "sliding window":
            return [sys, *recent]
        if strategy == "running summary":
            return [{"role": "system", "content": SYSTEM + "\n\nSummary of the earlier conversation:\n" + summary}, *recent]
        hits = bm25(question, [s for _, s in store], k=4)
        mem = "\n".join(f"- (turn {store[i][0]}) {store[i][1]}" for i in sorted(hits, key=lambda i: store[i][0]))
        return [{"role": "system", "content": SYSTEM + "\n\nWhat you remember about the user (later turns supersede "
                 "earlier ones):\n" + (mem or "(nothing relevant)")}, *recent]

    quiz = [(i, q, keys) for i, (_, q, keys) in enumerate(FACTS) if q]
    jobs = [(s, i, q, keys) for s in STRATEGIES for i, q, keys in quiz]

    async def answer(s, i, q, keys):
        ctx = context(s, q) + [{"role": "user", "content": q + " Answer in a few words."}]
        r = await brain.chat(ctx, max_tokens=60, temperature=0.0)
        ok = any(k in r.content.lower() for k in keys)
        if i == len(FACTS) - 1 and "lisbon" in r.content.lower() and "porto" not in r.content.lower():
            ok = False
        return {"strategy": s, "fact": i, "question": q, "answer": r.content.strip(), "correct": ok,
                "ago": turns - pos[i], "context_tokens": r.prompt_tokens}
    res = await gather_limited([answer(*j) for j in jobs], limit=24)

    # tokens in context as the conversation goes (what each strategy would send at turn t)
    growth = {s: [] for s in STRATEGIES}
    per_turn = [r.prompt_tokens for r in replies]  # rough token size of each user message + system
    turn_tok = [len(_words(c["content"])) * 1.3 for c in convo]
    for t in range(1, turns + 1):
        full = sum(turn_tok[:2 * t])
        win = sum(turn_tok[max(0, 2 * (t - window)):2 * t])
        summ = win + (len(_words(next((s for e, s in reversed(summaries) if e <= t), ""))) * 1.3)
        mem = win + 4 * 15
        for s, v in zip(STRATEGIES, (full, win, summ, mem)):
            growth[s].append((t, v + 30))
    return {"seed": seed, "msgs": msgs, "pos": pos, "convo": convo, "store": store, "summaries": summaries,
            "summary": summary, "results": res, "growth": growth, "mem_cost": mem_cost, "sum_cost": sum_cost,
            "per_turn": per_turn}


async def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=80)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(argv or [])
    brain = Brain(concurrency=24)
    head = [R.intro(
        "An LLM remembers nothing between calls: whatever is not in its context window does not exist for it. "
        f"So an agent in a long conversation needs a <b>memory design</b>. Here a personal assistant chats for "
        f"{a.turns} turns; {len(FACTS)} facts about the user are dropped in along the way (and one is later "
        f"updated: the user moves from Lisbon to Porto). Then every strategy is quizzed on every fact. "
        f"{a.seeds} conversations, each with the facts at different turns.")]
    log = []

    def live(msg):
        log.append(msg)
        R.live(*head, R.progress(msg, len(log) / (2 * a.seeds + 1)))

    runs = []
    for seed in range(a.seeds):
        runs.append(await run_seed(brain, a.turns, a.window, seed, live))
    res = [r for run in runs for r in run["results"]]
    n_q = len(res) // len(STRATEGIES)

    parts = list(head)
    parts.append(R.h3("The conversation, and where the facts are"))
    run0 = runs[0]
    cells = []
    fact_at = {t: i for i, t in run0["pos"].items()}
    for t, m in enumerate(run0["msgs"]):
        is_f = t in fact_at
        recent = t >= a.turns - a.window
        bg = R.YELLOW if is_f else (R._mix(R.BLUE, 0.35) if recent else R.SURFACE)
        cells.append(f'<span title="turn {t}: {R.esc(m)}" style="display:inline-block;width:11px;height:22px;'
                     f'margin:1px;border-radius:2px;background:{bg}"></span>')
    parts.append(R.intro("".join(cells) + f'<div style="font-size:12px;color:{R.INK2};margin-top:6px">'
                         f'one bar per turn of conversation 1 (hover to read it). <span style="color:{R.YELLOW}">■</span> '
                         f'a fact is planted · <span style="color:{R.BLUE}">■</span> the last {a.window} turns, which '
                         "every bounded strategy keeps verbatim</div>"))

    # recall by strategy and by fact
    acc = {s: statistics.mean(r["correct"] for r in res if r["strategy"] == s) for s in STRATEGIES}
    quiz = [i for i, f in enumerate(FACTS) if f[1]]
    grid = [[statistics.mean(r["correct"] for r in res if r["strategy"] == s and r["fact"] == i) for i in quiz]
            for s in STRATEGIES]
    tips = [[" | ".join(f"seed {r_['seed']}: " + next((x["answer"] for x in r_["results"] if x["strategy"] == s and x["fact"] == i), "")
                        for r_ in runs)[:400] for i in quiz] for s in STRATEGIES]
    parts.append(R.h3("Who remembered what"))
    parts.append(R.row(
        R.bars([(s, acc[s]) for s in STRATEGIES], f"recall over {n_q} questions", fmt="{:.0%}",
               colors=[COLORS[s] for s in STRATEGIES], width=460),
        R.heatmap(STRATEGIES, [LABELS[i] for i in quiz], grid,
                  title=f"share of the {a.seeds} conversations where the fact was recalled (hover for the answers)",
                  tips=tips, cell=52)))
    se = R.se_prop(0.5, n_q)

    # recall against distance
    buckets = [(0, a.window), (a.window, 2 * a.window), (2 * a.window, a.turns // 2), (a.turns // 2, a.turns + 1)]
    lines = {}
    for s in STRATEGIES:
        pts = []
        for lo, hi in buckets:
            xs = [r["correct"] for r in res if r["strategy"] == s and lo <= r["ago"] < hi]
            if xs:
                pts.append(((lo + hi) / 2, statistics.mean(xs)))
        lines[s] = pts
    parts.append(R.line_chart(lines, "recall against how long ago the fact was said", "turns ago (bucket middle)",
                              "recall", colors=COLORS, ylim=(0, 1), markers=True))
    parts.append(R.explain(
        how=f"Each question's fact was said some number of turns before the quiz. The sliding window keeps only the "
            f"last {a.window} turns; the summary and long-term memory also keep those, plus whatever they carried forward."))

    # cost
    ctx_tok = {s: statistics.mean(r["context_tokens"] for r in res if r["strategy"] == s) for s in STRATEGIES}
    upkeep = {"full context": 0, "sliding window": 0,
              "running summary": statistics.mean(run["sum_cost"] for run in runs),
              "long-term memory": statistics.mean(run["mem_cost"] for run in runs)}
    parts.append(R.h3("What each memory costs"))
    parts.append(R.row(
        R.line_chart(runs[0]["growth"], "context size if the user asked a question at turn t (estimated)",
                     "turn", "tokens in context", colors=COLORS),
        R.table(["strategy", "recall", "context tokens per question", "upkeep tokens per conversation"],
                [[s, R.pct(acc[s]), f"{ctx_tok[s]:,.0f}", f"{upkeep[s]:,.0f}"] for s in STRATEGIES],
                caption="upkeep = the extra LLM calls the memory itself makes (summarising, extracting facts)")))

    # the update
    upd = len(FACTS) - 1
    moved = {s: [r for r in res if r["strategy"] == s and r["fact"] == upd] for s in STRATEGIES}
    stale = {s: sum("lisbon" in r["answer"].lower() and "porto" not in r["answer"].lower() for r in moved[s]) for s in STRATEGIES}

    # context engineering: show what is actually sent
    parts.append(R.h3("Context engineering: what each strategy actually sends"))
    q = FACTS[0][1]
    hits = bm25(q, [s for _, s in run0["store"]], k=4)
    parts.append(R.row(
        R.intro(f"<b>Running summary</b> at the end of conversation 1:<br><span style='white-space:pre-wrap'>"
                f"{R.esc(run0['summary'])}</span>"),
        R.intro(f"<b>Long-term memory</b>: {len(run0['store'])} facts extracted from {a.turns} messages. Retrieved for "
                f"<i>{R.esc(q)}</i>:<br>" + "<br>".join(f"· turn {run0['store'][i][0]}: {R.esc(run0['store'][i][1])}" for i in hits)
                + "<details><summary>the whole store</summary>" + "<br>".join(f"turn {t}: {R.esc(s)}" for t, s in run0["store"])
                + "</details>")))

    full, win, summ, mem = (acc[s] for s in STRATEGIES)
    parts.append(R.takeaways([
        f"Full context recalled {R.pct(full)} and the sliding window {R.pct(win)}: the window is "
        f"{R.gap_words(full, win, se * 1.41)} behind, because facts older than {a.window} turns simply are not there.",
        f"The running summary recalled {R.pct(summ)} and long-term memory {R.pct(mem)}, at "
        f"{ctx_tok['running summary']:,.0f} and {ctx_tok['long-term memory']:,.0f} context tokens per question vs "
        f"{ctx_tok['full context']:,.0f} for full context.",
        f"Long-term memory vs the running summary: {R.gap_words(mem, summ, se * 1.41)}.",
        f"The update (Lisbon → Porto): answered with the stale city {', '.join(f'{s}: {stale[s]}/{len(moved[s])}' for s in STRATEGIES)}. "
        "A memory store keeps both statements, so it needs a rule (here: later turns win) to resolve them.",
        "Context engineering is the design choice here: every strategy decides what the model gets to see, and "
        "that decision, not the model, set the recall.",
    ]))
    for run in runs[:1]:
        rows = [[r["strategy"], R.esc(r["question"]), r["ago"], "✓" if r["correct"] else "✗", R.esc(r["answer"][:120])]
                for r in sorted(run["results"], key=lambda r: (r["fact"], STRATEGIES.index(r["strategy"])))]
        parts.append(R.details("Every answer in conversation 1", R.table(["strategy", "question", "turns ago", "", "answer"], rows)))
    parts.append(R.details("Brain usage", R.text(json.dumps(brain.usage(), indent=1))))
    return parts


if __name__ == "__main__":
    import pathlib
    import sys
    out = asyncio.run(main(sys.argv[1:]))
    pathlib.Path("ch04_smoke.html").write_text(R.STYLE + "".join(out))
    print("wrote ch04_smoke.html")
