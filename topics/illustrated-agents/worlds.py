"""A tiny grid world for agents to act in: the book's "environment, sensors, actuators".

    #  wall          .  floor        G  goal
    A  start         r b  keys       R B  doors (walk into one holding its key to unlock)

Sensors: `look()` describes what the agent can see. With `fog=True` it sees only a 5x5
window around itself (chapter 6: planning when you can't see the whole map).
Actuators: `move(direction, steps)`. Keys are picked up by stepping on them.

Everything the reports need is recorded as it happens (`frames`: one snapshot per move),
and `optimal_steps()` solves the level by breadth-first search over (cell, keys held), so a
trajectory can be scored against the shortest possible route.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from tinyagent import tool

LEVELS: dict[str, list[str]] = {
    "open-room": [
        "#######",
        "#A....#",
        "#.....#",
        "#..#..#",
        "#.....#",
        "#....G#",
        "#######",
    ],
    "maze": [
        "#########",
        "#A..#...#",
        "###.#.#.#",
        "#...#.#.#",
        "#.###.#.#",
        "#.....#G#",
        "#########",
    ],
    "key-door": [
        "#########",
        "#A..#..G#",
        "#...#...#",
        "#...R...#",
        "#.r.#...#",
        "#########",
    ],
    "two-keys": [
        "############",
        "#A..#.b.#.G#",
        "#...R...B..#",
        "#r..#...#..#",
        "############",
    ],
    # chapter 6: big enough that a 5x5 window hides the keys, the doors and the goal at the start
    "dark-keys": [
        "###############",
        "#A..#.....#..G#",
        "#...#.###.#...#",
        "#...R...#.B...#",
        "###.###.#.#####",
        "#r....#..b....#",
        "###############",
    ],
}
KEY_NAMES = {"r": "red", "b": "blue"}
DIRS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


@dataclass
class Frame:
    pos: tuple[int, int]
    grid: list[str]
    keys: list[str]
    event: str = ""


@dataclass
class GridWorld:
    level: str
    fog: bool = False
    grid: list[list[str]] = field(init=False)
    pos: tuple[int, int] = field(init=False)
    keys: list[str] = field(default_factory=list)
    moves: int = 0           # cells actually moved
    bumps: int = 0           # moves into walls / locked doors
    reached: bool = False
    frames: list[Frame] = field(default_factory=list)
    trail: list[tuple[int, int]] = field(default_factory=list)
    seen: set = field(default_factory=set)   # every cell the robot has had in view

    def __post_init__(self):
        rows = LEVELS[self.level]
        self.grid = [list(r) for r in rows]
        for i, r in enumerate(rows):
            if "A" in r:
                self.pos = (i, r.index("A"))
                self.grid[i][r.index("A")] = "."
        self.trail = [self.pos]
        self._snap("start")

    # ── state ──
    def _snap(self, event: str) -> None:
        r0, c0 = self.pos
        self.seen |= {(r, c) for r in range(r0 - 2, r0 + 3) for c in range(c0 - 2, c0 + 3)}
        self.frames.append(Frame(self.pos, ["".join(r) for r in self.grid], list(self.keys), event))

    def cell(self, r: int, c: int) -> str:
        if 0 <= r < len(self.grid) and 0 <= c < len(self.grid[0]):
            return self.grid[r][c]
        return "#"

    def visible(self, r: int, c: int) -> bool:
        return not self.fog or (abs(r - self.pos[0]) <= 2 and abs(c - self.pos[1]) <= 2)

    # ── sensors ──
    def describe(self) -> str:
        r0, c0 = self.pos
        held = ", ".join(f"{KEY_NAMES[k]} key" for k in self.keys) or "nothing"
        lines = ["    " + "".join(str(c % 10) for c in range(len(self.grid[0])))]
        for r, row in enumerate(self.grid):
            s = "".join("@" if (r, c) == self.pos else (ch if self.visible(r, c) else "?")
                        for c, ch in enumerate(row))
            lines.append(f"{r:>3} {s}")
        around = []
        for d, (dr, dc) in DIRS.items():
            ch = self.cell(r0 + dr, c0 + dc)
            around.append(f"{d}: {_NAMES.get(ch, ch)}")
        view = "You see a 5x5 window around you ('?' = not visible from here)." if self.fog else ""
        return (f"You are at row {r0}, col {c0} (shown as @). You are holding: {held}.\n"
                f"Next to you: {'; '.join(around)}.\n{view}\n"
                "Map legend: # wall, . floor, G goal, r/b red/blue key, R/B red/blue locked door.\n"
                + "\n".join(lines))

    def explored(self) -> str:
        """The map as far as the robot has seen it so far ('?' = never in view)."""
        lines = ["    " + "".join(str(c % 10) for c in range(len(self.grid[0])))]
        for r, row in enumerate(self.grid):
            lines.append(f"{r:>3} " + "".join("@" if (r, c) == self.pos else (ch if (r, c) in self.seen or not self.fog else "?")
                                               for c, ch in enumerate(row)))
        return "\n".join(lines)

    # ── actuators ──
    def step(self, direction: str) -> str:
        dr, dc = DIRS[direction]
        r, c = self.pos[0] + dr, self.pos[1] + dc
        ch = self.cell(r, c)
        if ch == "#":
            self.bumps += 1
            return "bumped into a wall"
        if ch in "RB":
            need = ch.lower()
            if need not in self.keys:
                self.bumps += 1
                return f"the {KEY_NAMES[need]} door is locked; you need the {KEY_NAMES[need]} key"
            self.grid[r][c] = "."
            event = f"unlocked the {KEY_NAMES[need]} door"
        elif ch in "rb":
            self.keys.append(ch)
            self.grid[r][c] = "."
            event = f"picked up the {KEY_NAMES[ch]} key"
        elif ch == "G":
            self.reached = True
            event = "reached the goal!"
        else:
            event = ""
        self.pos = (r, c)
        self.moves += 1
        self.trail.append(self.pos)
        self._snap(event or f"moved {direction}")
        return event or "ok"

    def move(self, direction: str, steps: int = 1) -> str:
        if direction not in DIRS:
            return json.dumps({"error": f"direction must be one of {list(DIRS)}"})
        steps = max(1, min(int(steps), 10))
        events = []
        for i in range(steps):
            ev = self.step(direction)
            if ev != "ok":
                events.append(f"after {i + (0 if 'bumped' in ev or 'locked' in ev else 1)} step(s): {ev}")
            if "bumped" in ev or "locked" in ev or self.reached:
                break
        if not events:
            events.append(f"moved {direction} {steps} step(s)")
        if "bumped" in events[-1] or "locked" in events[-1]:  # a frame for the failed move too
            self._snap(events[-1].split(": ", 1)[-1])
        return "; ".join(events) + "\n\n" + self.describe()

    def tools(self) -> list:
        world = self

        @tool
        def move(direction: Literal["up", "down", "left", "right"], steps: int = 1) -> str:
            """Walk in a straight line. Stops early at a wall, a locked door, or the goal.
            Stepping onto a key picks it up; walking into a door while holding its key unlocks it.

            Args:
                direction: up, down, left or right (up = row - 1, left = col - 1)
                steps: how many cells to walk, 1 to 10
            """
            return world.move(direction, steps)

        @tool
        def look() -> str:
            """Describe your surroundings: your position, what you hold, and the map."""
            return world.describe()

        return [move, look]

    # ── scoring ──
    def optimal_steps(self) -> int:
        return optimal_steps(self.level)


_NAMES = {"#": "wall", ".": "floor", "G": "the goal", "r": "the red key", "b": "the blue key",
          "R": "the red locked door", "B": "the blue locked door"}


def optimal_steps(level: str) -> int:
    rows = LEVELS[level]
    start = next((i, r.index("A")) for i, r in enumerate(rows) if "A" in r)
    seen = {(start, frozenset())}
    q = deque([(start, frozenset(), 0)])
    while q:
        (r, c), keys, d = q.popleft()
        for dr, dc in DIRS.values():
            nr, nc = r + dr, c + dc
            ch = rows[nr][nc]
            if ch == "#" or (ch in "RB" and ch.lower() not in keys):
                continue
            nk = keys | {ch} if ch in "rb" else keys
            if ch == "G":
                return d + 1
            if ((nr, nc), nk) not in seen:
                seen.add(((nr, nc), nk))
                q.append(((nr, nc), nk, d + 1))
    return -1


# ── drawing ─────────────────────────────────────────────────────────────────────

_FILL = {"#": "#5c5b56", ".": "#1f1f1e", "G": "#14532d", "r": "#1f1f1e", "b": "#1f1f1e",
         "R": "#7f1d1d", "B": "#1e3a8a"}
_ICON = {"G": "🏁", "r": "🔑", "b": "🔑", "R": "🚪", "B": "🚪"}
_TINT = {"r": "#e66767", "b": "#3987e5", "R": "#e66767", "B": "#3987e5"}


def svg(frame: Frame, trail: list[tuple[int, int]] | None = None, cell: int = 30,
        fog: bool = False, plan: list[tuple[int, int]] | None = None) -> str:
    """One frame of the world as inline SVG: walls, keys, doors, the trail walked so far,
    and (chapter 6) the cells the agent's plan says it will visit."""
    rows = frame.grid
    h, w = len(rows), len(rows[0])
    g = [f'<svg width="{w * cell}" height="{h * cell}" viewBox="0 0 {w * cell} {h * cell}" '
         f'style="background:#0d0d0d;border-radius:6px">']
    trail_set = set(trail or [])
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            x, y = c * cell, r * cell
            hidden = fog and not (abs(r - frame.pos[0]) <= 2 and abs(c - frame.pos[1]) <= 2)
            fill = "#0f0f0e" if hidden else _FILL.get(ch, "#1f1f1e")
            g.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="4" fill="{fill}"/>')
            if (r, c) in trail_set and ch != "#":
                g.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="4" '
                         f'fill="#3987e5" opacity="0.22"/>')
            if plan and (r, c) in plan:
                g.append(f'<circle cx="{x + cell / 2}" cy="{y + cell / 2}" r="3" fill="#c98500"/>')
            if ch in _ICON and not hidden:
                if ch in _TINT:
                    g.append(f'<rect x="{x + 3}" y="{y + 3}" width="{cell - 6}" height="{cell - 6}" rx="4" '
                             f'fill="none" stroke="{_TINT[ch]}" stroke-width="2"/>')
                g.append(f'<text x="{x + cell / 2}" y="{y + cell * 0.7}" font-size="{cell * 0.55}" '
                         f'text-anchor="middle">{_ICON[ch]}</text>')
    r, c = frame.pos
    g.append(f'<text x="{c * cell + cell / 2}" y="{r * cell + cell * 0.72}" font-size="{cell * 0.62}" '
             f'text-anchor="middle">🤖</text>')
    g.append("</svg>")
    return "".join(g)


def png(frame: Frame, cell: int = 48) -> bytes:
    """The same frame as a PNG, drawn with plain shapes (chapter 9: the agent looks at this
    picture instead of reading the text map)."""
    import io

    from PIL import Image, ImageDraw
    rows = frame.grid
    h, w = len(rows), len(rows[0])
    img = Image.new("RGB", (w * cell, h * cell), "#0d0d0d")
    d = ImageDraw.Draw(img)
    colors = {"#": "#6b6b66", ".": "#e8e6df", "G": "#22c55e", "R": "#dc2626", "B": "#2563eb",
              "r": "#e8e6df", "b": "#e8e6df"}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            x, y = c * cell, r * cell
            d.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2], fill=colors.get(ch, "#e8e6df"))
            if ch in "rb":  # a key: a small coloured diamond
                k = {"r": "#dc2626", "b": "#2563eb"}[ch]
                m, s = (x + cell // 2, y + cell // 2), cell // 4
                d.polygon([(m[0], m[1] - s), (m[0] + s, m[1]), (m[0], m[1] + s), (m[0] - s, m[1])], fill=k)
    r, c = frame.pos
    d.ellipse([c * cell + 8, r * cell + 8, c * cell + cell - 8, r * cell + cell - 8], fill="#f59e0b")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    for name in LEVELS:
        w = GridWorld(name)
        print(name, "optimal", optimal_steps(name))
    print(GridWorld("two-keys").describe())
