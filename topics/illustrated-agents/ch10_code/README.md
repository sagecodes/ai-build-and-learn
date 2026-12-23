# Chapter 10: code agents

**Run:** `flyte run pipeline.py ch10_code`  ·  locally `python -m ch10_code.code_agent`

## The idea

HumanEval's 164 Python functions (a docstring in, a function out, graded by hidden unit tests), solved twice by the same model:

- **one shot**: write the function once; nothing runs
- **code agent**: a `run_python` tool (the docstring examples run automatically as doctests, and it can add its own asserts), up to five runs, then `submit`

Both are graded on the hidden tests, which the agent never sees. **Model-written code never runs in the chapter's pod**: the problems are split into shards, each shard is a Flyte action in its own sandbox pod, and every execution there is a subprocess with a timeout.

## What the report shows

- tiles: pass rates, problems fixed by the loop, problems broken by it
- one square per problem, coloured by when the agent's drafts first passed
- runs needed per problem, the error types it hit, and one fix as a diff with the error that prompted it

## Results

Qwen4-35B-A3B on all 164 HumanEval problems, 4 sandbox pods, up to 5 runs per problem (run `rv9l8mj52bg5wjr4qlkf`):

| mode | pass | |
|---|---|---|
| one shot | 94% | 154/164 |
| code agent (run_python, up to 5 runs) | 98% | 161/164 |

- The loop fixed 9 problems and broke 2. The gain is inside the noise at 164 problems (+4 pts, under 2 standard errors); an earlier run gave 92% vs 97%, fixing 11 and breaking 3.
- 144 problems passed on the agent's first run; it averaged 1.6 runs per problem. The errors it read in its own runs were mostly AssertionError (34), NameError (12) and timeouts (3).
- 16 problems went from a first draft that fails the hidden tests to a last draft that passes. The report shows one up close: HumanEval/10, where the first draft returned nothing for an empty string and the doctest said so.
- What breaks: some HumanEval docstring examples are themselves wrong, so a visible test can push the agent to "fix" correct code. A code agent is only as good as the tests it can run.
