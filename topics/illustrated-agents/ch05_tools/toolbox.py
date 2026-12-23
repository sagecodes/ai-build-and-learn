"""The tools chapter 5 hands to TinyAgent, shared by the in-process version and the MCP server.

  calculator(expression)        exact arithmetic the model would otherwise do in its head
  inventory(sku, warehouse)     a private database: no model can know these numbers
  today()                       the date: a model's weights are frozen in the past

`inventory` comes in two flavours for the tool-learning experiment: well documented with
helpful errors, and cryptic with terse ones. Same function underneath.
"""

from __future__ import annotations

import ast
import datetime as dt
import operator
import random

WAREHOUSES = {"LIS": "Lisbon", "OPO": "Porto", "OSL": "Oslo"}
SKUS = [f"SKU-{n}" for n in (1042, 2210, 3381, 4471, 5096, 6620, 7313, 8857)]
_rng = random.Random(7)
STOCK = {(s, w): _rng.randint(0, 900) for s in SKUS for w in WAREHOUSES}
ITEM = dict(zip(SKUS, ["oak desk", "desk lamp", "monitor arm", "office chair", "standing mat",
                       "cable tray", "whiteboard", "footrest"]))

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}


def calculate(expression: str) -> str:
    """Safe arithmetic: numbers and + - * / ** % // only."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("only numbers and + - * / ** % // are allowed")
    v = ev(ast.parse(expression.replace("^", "**").replace(",", ""), mode="eval").body)
    return str(round(v, 6) if isinstance(v, float) else v)


def lookup(sku: str, warehouse: str, helpful: bool = True) -> str:
    sku_n = sku.strip().upper()
    if not sku_n.startswith("SKU-") and sku_n.isdigit():
        sku_n = "SKU-" + sku_n
    wh = warehouse.strip().upper()
    if sku_n not in SKUS:
        return (f"error: unknown sku {sku!r}. SKUs look like 'SKU-4471'; known: {', '.join(SKUS)}" if helpful
                else "ERR 404")
    if wh not in WAREHOUSES:
        by_city = {v.lower(): k for k, v in WAREHOUSES.items()}
        return (f"error: unknown warehouse {warehouse!r}. Use a code: "
                + ", ".join(f"{k} ({v})" for k, v in WAREHOUSES.items())
                + (f". Did you mean {by_city[warehouse.strip().lower()]}?" if warehouse.strip().lower() in by_city else "")
                if helpful else "ERR 400")
    return f"{STOCK[sku_n, wh]} units of {sku_n} ({ITEM[sku_n]}) in {WAREHOUSES[wh]} ({wh})"


def today() -> str:
    d = dt.date.today()
    return f"{d.isoformat()} ({d.strftime('%A')})"


# ── the question set ────────────────────────────────────────────────────────────

def questions(seed: int = 0) -> list[dict]:
    """Four kinds, eight each. `keys`: any of these in the answer counts as right."""
    rng = random.Random(seed)
    qs = []
    for _ in range(8):
        a, b, c = rng.randint(1000, 99999), rng.randint(100, 9999), rng.randint(2, 9)
        expr = rng.choice([f"{a} * {b}", f"{a} * {b} - {c}", f"({a} + {b}) * {c * 1013}"])
        v = int(eval(expr))  # noqa: S307 - our own generated expression
        qs.append({"kind": "arithmetic", "q": f"What is {expr}?", "keys": [str(v), f"{v:,}"]})
    for _ in range(8):
        s, w = rng.choice(SKUS), rng.choice(list(WAREHOUSES))
        qs.append({"kind": "private data", "q": f"How many units of {s} ({ITEM[s]}) are in stock in our "
                   f"{WAREHOUSES[w]} warehouse?", "keys": [str(STOCK[s, w])], "sku": s, "wh": w})
    d = dt.date.today()
    for q, keys in [("What is today's date?", [d.isoformat(), d.strftime("%B %-d")]),
                    ("What day of the week is it today?", [d.strftime("%A")]),
                    ("What year is it right now?", [str(d.year)]),
                    ("What month is it?", [d.strftime("%B")]),
                    ("How many days are left until the end of this month?", None),
                    ("Is today a weekend day?", ["yes" if d.weekday() >= 5 else "no"]),
                    ("What date will it be 10 days from today?", [(d + dt.timedelta(days=10)).isoformat(),
                                                                 (d + dt.timedelta(days=10)).strftime("%B %-d")]),
                    ("What date was it exactly one week ago?", [(d - dt.timedelta(days=7)).isoformat(),
                                                                (d - dt.timedelta(days=7)).strftime("%B %-d")])]:
        if keys is None:
            import calendar
            left = calendar.monthrange(d.year, d.month)[1] - d.day
            keys = [str(left)]
        qs.append({"kind": "today's date", "q": q, "keys": keys})
    for q, keys in [("What is the capital of Australia?", ["canberra"]), ("Who wrote Pride and Prejudice?", ["austen"]),
                    ("What is the chemical symbol for gold?", ["au"]), ("How many legs does a spider have?", ["8", "eight"]),
                    ("What planet is known as the Red Planet?", ["mars"]), ("What is the boiling point of water in Celsius at sea level?", ["100"]),
                    ("In which ocean is Madagascar?", ["indian"]), ("What language is spoken in Brazil?", ["portuguese"])]:
        qs.append({"kind": "general knowledge", "q": q, "keys": keys})
    return qs
