# Chapter 6: planning and reflection, in the dark

**Run:** `flyte run pipeline.py ch06_planning`  ·  locally `python -m ch06_planning.planning`

## The idea

With the whole map visible (chapter 1) a plan is just a route. Here the robot sees only a **5x5 window** around itself, so the keys, doors and goal start out hidden, and a plan made at the start is a guess. Four strategies, each with a budget of 16 moves per attempt:

| strategy | how it decides |
|---|---|
| ReAct | one line of reasoning, one move, look at the result, repeat |
| plan-then-execute | write the whole route as JSON up front (guessing through unknown cells), then run it blind |
| plan + replan | run the plan, but stop and plan again on a surprise (a wall, a locked door, the plan running out) |
| Reflexion | ReAct with up to three attempts; after a failure it writes a lesson (with the map as far as it saw it), and later attempts read every lesson |

Three levels, including `dark-keys` (28 moves at best, two keys, two doors). Reflexion is the chapter's "agents that continuously improve": the model never changes, only the lessons it carries.

## What the report shows

- the true maps (which the robot never sees like this)
- success heatmap and cost per strategy
- Reflexion's success by attempt next to plain ReAct, with the lessons it wrote itself
- plan replays: the window each plan was made from, with amber dots where the plan meant to walk, next to where the robot really went

## Results

Qwen4-35B-A3B in the fog, 3 levels x 4 runs, 16 moves per attempt (run `rnx9tqhz7gv4wqdp6cjh`):

| strategy | maze | two-keys | dark-keys | overall | LLM calls per episode |
|---|---|---|---|---|---|
| ReAct | 50% | 100% | 25% | 58% | 14.3 |
| plan-then-execute | 0% | 0% | 0% | 0% | 1.0 |
| plan + replan | 0% | 0% | 0% | 0% | 4.8 |
| Reflexion (3 attempts) | 100% | 100% | 75% | 92% | 20.8 |

- A route guessed through cells it has never seen walks into walls; even replanning on every surprise ran out of moves. In the fog, one move at a time with fresh eyes wins.
- Reflexion solved 75% on its first attempt (plain ReAct, so the gap to 58% is run-to-run noise) and 92% within three, with no change to the model: only the lessons it wrote about its own failures. In an earlier run the retries added nothing (83% to 83%), so treat the gain as real but noisy at 12 runs.
