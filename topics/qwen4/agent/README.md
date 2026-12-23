# A research agent on Qwen4, every tool call a Flyte task

Qwen4-35B-A3B (served by `../serve`) answers research questions with three tools:

| tool | runs as | what it does |
| --- | --- | --- |
| `web_search(query)` | Flyte task, `qwen4-agent-tools` env | Tavily search (if the project has a `TAVILY_API_KEY` secret), otherwise [ddgs](https://github.com/deedy5/ddgs), open-source metasearch with no key |
| `fetch_page(url, find, offset)` | Flyte task | the readable text of a page (trafilatura), 12k chars per call; `find` jumps to the passages around a word, `offset` pages through |
| `run_python(code)` | Flyte task in a **separate sandbox image** | runs model-written code, returns stdout and every matplotlib figure as a PNG |

The loop is plain OpenAI tool calling against vLLM (its `qwen4` tool parser turns the
model's tool-call tokens into `tool_calls`). Flyte adds:

- each tool call is its own action: own pod, inputs and outputs in the UI, retries
- the calls of one turn run concurrently
- model-written code never runs in the agent's pod
- **a vision loop**: Qwen4 is natively multimodal, so when its code draws a chart the PNG goes
  back to the model as an image, and it checks its own plot before answering
- a live report with the whole trajectory: thinking, calls, results, charts, answer

## Run it

```bash
# once: the Tavily key (prompted for, so it stays out of shell history)
flyte create secret TAVILY_API_KEY --project qwen4 --domain development

flyte run agent.py research --question "What were the last five years of global EV sales? Plot the growth."
flyte run agent.py research_batch            # the three demo questions in agent.py
QWEN4_SEARCH=ddgs flyte run agent.py research --question "..."   # no Tavily key
```

Needs the vLLM app from `../serve` up (`python ../serve/vllm_server.py`).

## What the first run taught it

The first version ran out of its 16 turns without answering. The trajectory showed why:
the 1990 table it needed sat past the 12,000-character cut of a long Wikipedia page, so the
model re-fetched the same page, got the same truncated text, then tried ever more specific
searches (exact census figures in quotes) that came back empty. Four fixes, all in the
tools and the loop rather than the prompt alone:

1. `fetch_page` grew `find` and `offset`, and its truncation note says how to use them.
2. An empty search returns a hint (broader keywords, drop exact figures) instead of an error.
3. A turn budget said out loud: with 4 turns left the model is told to stop researching and
   chart and answer; on the last turn tool calls are switched off (`tool_choice="none"`).
4. **A fact-check pass.** The first Tavily run answered in 4 minutes with a confident table
   whose "1990" column was really the 2010 census (Tokyo's 23 wards: 8,945,695 is 2010; 1990
   was 8,163,573), so its conclusion was wrong. Now, the first time the model tries to stop,
   the loop asks it to find the passage behind every figure and check place, year and unit
   (`VERIFY` in `agent.py`, `verify=False` to skip). The report shows the draft, then the
   checked final answer.

## The same question, four ways

"Compare the populations of the five largest cities in Japan today with 1990. Which grew
fastest? Make a chart." (reasoning_effort=high)

| run | search | turns | tool calls | time | result |
| --- | --- | --- | --- | --- | --- |
| first version | ddgs | 16 (cap) | 32 | 20 min | no answer: re-fetched a truncated page until out of turns |
| + `find`/`offset`, turn budget | ddgs | 22 | 23 | 12 min | correct 1990 figures |
| + Tavily | Tavily | 5 | 6 | 4 min | fast, chart self-corrected, but **2010 figures labelled 1990** |
| + fact-check pass | Tavily | 22 | 36 | 18 min | every figure quoted from its source and cross-checked; fixed 5 errors in its own draft |

Search quality made it fast; the tools made it possible; the verification pass made it right.
