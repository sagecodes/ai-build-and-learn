"""HTML building blocks for the Flyte reports.

The reports are meant to be readable by someone who has not read the chapter yet, so
most of this file is about explaining, not drawing:

  intro()        - a story card: what is being trained, on what, and what goes wrong
  explain()      - a "how to read this / what to notice" box under a visual
  takeaways()    - the chapter's points in plain words
  tokens()       - text drawn token by token, each token shaded by a number (its loss,
                   its reward, its advantage, ...), with the exact value on hover. This
                   is the language-model version of "watch the network light up".
  chat_card()    - one prompt and its completion(s), the way a person would read them
  line_chart()   - an SVG line chart with a hover crosshair and a direct label per line
  slider()       - any list of HTML frames behind a scrubber and a play button
  live()         - repaint the report while a chapter is still running
  trajectory()   - an agent run replayed step by step (task, think, act, observe, answer)
  heatmap()      - a labelled grid (task x repeat, strategy x fact)
  gantt()        - what ran at the same time (sub-agents, tool calls)

Colours are the dataviz reference palette's dark-mode steps (validated for colour-blind
separation on the dark surface), assigned in fixed order. Everything is self-contained
HTML with inline JS and SVG, so it renders inside a Flyte report with no assets.
"""

from __future__ import annotations

import base64
import html
import io
import itertools
import json
import logging

log = logging.getLogger(__name__)

SURFACE, PAGE, INK, INK2, MUTED = "#1a1a19", "#0d0d0d", "#f0efec", "#c3c2b7", "#898781"
GRID, AXIS = "#2c2c2a", "#383835"
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES
GOOD, WARN, BAD = "#0ca30c", "#fab219", "#d03b3b"
_ids = itertools.count()
# Element ids must be unique across chapters: the `illustrated_agents_book` report puts every chapter's section in
# one page (a tab each), and each section was numbered from 0 in its own pod.
_RUN = __import__("uuid").uuid4().hex[:6]

STYLE = (
    f"<style>body{{background:{PAGE};color:{INK};font-family:system-ui,-apple-system,'Segoe UI',"
    "sans-serif;line-height:1.45;margin:16px}"
    f"h2{{color:{INK}}}h3{{color:{INK};margin:26px 0 6px;border-bottom:1px solid {AXIS};padding-bottom:3px}}"
    f"pre{{background:{SURFACE};padding:12px;overflow-x:auto;font-size:13px;line-height:1.3;color:{INK2}}}"
    ".row{display:flex;gap:18px;flex-wrap:wrap;align-items:flex-start}"
    f".card{{background:{SURFACE};border-left:4px solid {BLUE};padding:10px 14px;"
    "border-radius:4px;margin:8px 0;max-width:980px}"
    f".card.note{{border-left-color:{YELLOW}}}"
    f".card.warn{{border-left-color:{RED}}}"
    ".card b{color:#fff}"
    f".tk{{white-space:pre-wrap;border-radius:2px;padding:0 0.5px;font-family:ui-monospace,monospace;"
    f"font-size:12.5px;line-height:1.9}}"
    ".tk.sp{color:#fff;font-weight:600}"
    f".tkbox{{background:{SURFACE};padding:10px 12px;border-radius:6px;max-width:980px;margin:6px 0;overflow-wrap:anywhere}}"
    f".tkbox .lbl{{color:{INK2};font-size:12px;margin-bottom:4px}}"
    f"table.t{{border-collapse:collapse;margin:6px 0;font-size:13px}}"
    f"table.t td,table.t th{{padding:4px 10px;text-align:left;border-bottom:1px solid {AXIS};"
    "font-variant-numeric:tabular-nums}"
    f"table.t th{{color:{INK2};font-weight:600}}"
    f".chat{{background:{SURFACE};border-radius:6px;padding:10px 12px;margin:6px 0;max-width:980px;"
    "font-size:13px}"
    f".chat .u{{color:{INK2};margin-bottom:6px}}"
    f".chat .a{{white-space:pre-wrap;color:{INK};overflow-wrap:anywhere;max-height:300px;overflow-y:auto}}"
    f".chat .m{{color:{MUTED};font-size:12px;margin-top:4px}}"
    f".pill{{display:inline-block;border-radius:10px;padding:0 8px;font-size:12px;margin-right:6px;"
    f"background:{AXIS};color:{INK}}}"
    f"details summary{{cursor:pointer;color:{INK2};margin:8px 0}}"
    "</style>"
)


# ── words ───────────────────────────────────────────────────────────────────────

def intro(body: str) -> str:
    return f'<div class="card">{body}</div>'


def explain(how: str = "", notice: str = "") -> str:
    parts = []
    if how:
        parts.append(f"<b>How to read this:</b> {how}")
    if notice:
        parts.append(f"<b>What to notice:</b> {notice}")
    return '<div class="card note">' + "<br>".join(parts) + "</div>"


def warn(body: str) -> str:
    return f'<div class="card warn">{body}</div>'


def takeaways(points: list[str]) -> str:
    items = "".join(f"<li>{p}</li>" for p in points)
    return f'<h3>The takeaways</h3><div class="card"><ul style="margin:4px 0">{items}</ul></div>'


def details(summary: str, body: str) -> str:
    return f"<details><summary>{html.escape(summary)}</summary>{body}</details>"


def text(s: str) -> str:
    return f"<pre>{html.escape(s)}</pre>"


def row(*parts: str) -> str:
    return '<div class="row">' + "".join(parts) + "</div>"


def h3(title: str) -> str:
    return f"<h3>{html.escape(title)}</h3>"


def table(header: list[str], rows: list[list], caption: str = "") -> str:
    th = "".join(f"<th>{html.escape(str(h))}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cap = f'<div style="font-size:12px;color:{INK2}">{caption}</div>' if caption else ""
    return f'<div>{cap}<table class="t"><tr>{th}</tr>{body}</table></div>'


def esc(s: str) -> str:
    return html.escape(s)


# ── tokens ──────────────────────────────────────────────────────────────────────

def _mix(hex_color: str, a: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{max(0.0, min(1.0, a)):.2f})"


def shade(v: float | None, vmax: float, diverging: bool = True, pos: str = BLUE, neg: str = RED) -> str:
    """Background for one value. Diverging: blue above zero, red below, transparent at
    zero. Sequential: one hue, transparent at zero, solid at vmax."""
    if v is None or vmax <= 0:
        return "transparent"
    a = abs(v) / vmax
    if diverging:
        return _mix(pos if v >= 0 else neg, 0.85 * a)
    return _mix(pos, 0.85 * min(1.0, max(0.0, v / vmax)))


def _tok_text(t: str) -> str:
    t = html.escape(t)
    return t.replace("\n", "↵\n")


def tokens(toks: list[str], values: list[float | None] | None = None, vmax: float | None = None,
           diverging: bool = True, fmt: str = "{:+.2f}", label: str = "", tips: list[str] | None = None,
           special: set[str] | None = None, pos: str = BLUE, neg: str = RED,
           colors: list[str] | None = None) -> str:
    """Text as tokens. values shade each token (None = unshaded); `colors` overrides with
    a fixed background per token (for categorical masks). Hover shows the value."""
    special = special or set()
    vals = values or [None] * len(toks)
    if vmax is None:
        finite = [abs(v) for v in vals if v is not None]
        vmax = max(finite) if finite else 1.0
    out = []
    for i, t in enumerate(toks):
        v = vals[i]
        bg = colors[i] if colors else shade(v, vmax, diverging, pos, neg)
        tip = tips[i] if tips else ("" if v is None else fmt.format(v))
        tip = f"{t!r}  {tip}".strip()
        cls = "tk sp" if t in special else "tk"
        out.append(f'<span class="{cls}" style="background:{bg}" title="{html.escape(tip)}">'
                   f"{_tok_text(t)}</span>")
    lbl = f'<div class="lbl">{label}</div>' if label else ""
    return f'<div class="tkbox">{lbl}<div>{"".join(out)}</div></div>'


def scale_legend(left: str, right: str, diverging: bool = True, pos: str = BLUE, neg: str = RED) -> str:
    if diverging:
        grad = f"linear-gradient(90deg,{_mix(neg, .85)},{_mix(neg, 0)},{_mix(pos, 0)},{_mix(pos, .85)})"
    else:
        grad = f"linear-gradient(90deg,{_mix(pos, 0)},{_mix(pos, .85)})"
    return (f'<div style="display:flex;align-items:center;gap:8px;font-size:12px;color:{INK2};margin:4px 0">'
            f'<span>{left}</span><span style="width:160px;height:10px;border-radius:3px;'
            f'background:{grad};border:1px solid {AXIS}"></span><span>{right}</span></div>')


def chat_card(prompt: str, response: str, meta: str = "", title: str = "", width: int | None = None) -> str:
    w = f"max-width:{width}px;" if width else ""
    t = f'<div style="font-weight:600;margin-bottom:4px">{html.escape(title)}</div>' if title else ""
    m = f'<div class="m">{meta}</div>' if meta else ""
    return (f'<div class="chat" style="{w}">{t}<div class="u">👤 {html.escape(prompt)}</div>'
            f'<div class="a">🤖 {html.escape(response)}</div>{m}</div>')


# ── charts ──────────────────────────────────────────────────────────────────────

def _nice(lo: float, hi: float, n: int = 5) -> list[float]:
    import math
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v <= hi + step * 0.5:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _fmt_num(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}" if abs(v) >= 0.01 or v == 0 else f"{v:.0e}"


def line_chart(series: dict[str, list[tuple[float, float]]], title: str, xlabel: str, ylabel: str,
               width: int = 620, height: int = 300, colors: dict[str, str] | None = None,
               ylim: tuple[float, float] | None = None, bands: dict[str, list[tuple[float, float, float]]] | None = None,
               hline: tuple[float, str] | None = None, logx: bool = False, markers: bool = False) -> str:
    """Lines with a hover crosshair that reads out every series at that x. One series
    needs no legend (the title names it); several get a legend and a label at the end
    of each line. `bands` = {name: [(x, lo, hi), ...]} draws a shaded spread (seeds)."""
    import math
    uid = f"lc{_RUN}{next(_ids)}"
    names = list(series)
    colors = colors or {}
    col = {n: colors.get(n, SERIES[i % len(SERIES)]) for i, n in enumerate(names)}
    tx = (lambda x: math.log10(max(x, 1e-9))) if logx else (lambda x: x)
    pts = [(tx(x), y) for s in series.values() for x, y in s]
    for b in (bands or {}).values():
        pts += [(tx(x), lo) for x, lo, _ in b] + [(tx(x), hi) for x, _, hi in b]
    if not pts:
        return ""
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = ylim or (min(p[1] for p in pts), max(p[1] for p in pts))
    if hline:
        y0, y1 = min(y0, hline[0]), max(y1, hline[0])
    if y1 == y0:
        y1 = y0 + 1
    pad_y = (y1 - y0) * 0.06 if not ylim else 0
    y0, y1 = y0 - pad_y, y1 + pad_y
    if x1 == x0:
        x1 = x0 + 1
    longest = max((len(n) for n in names), default=0)
    L, R, T, B = 56, (min(240, 24 + int(6.4 * longest)) if len(names) > 1 else 20), 14, 40
    width += R - 120 if len(names) > 1 else 0  # the plot keeps its size; the labels get their own room
    W, H = width - L - R, height - T - B
    sx = lambda x: L + (tx(x) - x0) / (x1 - x0) * W  # noqa: E731
    sy = lambda y: T + (1 - (y - y0) / (y1 - y0)) * H  # noqa: E731
    g = [f'<rect x="0" y="0" width="{width}" height="{height}" rx="6" fill="{SURFACE}"/>']
    for t in _nice(y0, y1):
        if y0 <= t <= y1:
            g.append(f'<line x1="{L}" x2="{L + W}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="{GRID}"/>'
                     f'<text x="{L - 6}" y="{sy(t) + 4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">'
                     f"{_fmt_num(t)}</text>")
    if logx:
        xt = [10 ** k for k in range(math.floor(x0), math.ceil(x1) + 1)]
        xt = [v for v in xt if x0 - 1e-9 <= math.log10(v) <= x1 + 1e-9]
        sub = [m * 10 ** k for k in range(math.floor(x0), math.ceil(x1) + 1) for m in (2, 4, 8)]
        xt = sorted(set(xt + [v for v in sub if x0 <= math.log10(v) <= x1])) if len(xt) < 4 else xt
    else:
        xt = [t for t in _nice(x0, x1) if x0 <= t <= x1]
    for t in xt:
        g.append(f'<text x="{sx(t):.1f}" y="{T + H + 16}" fill="{MUTED}" font-size="11" text-anchor="middle">'
                 f"{_fmt_num(t)}</text>")
    g.append(f'<line x1="{L}" x2="{L + W}" y1="{T + H}" y2="{T + H}" stroke="{AXIS}"/>')
    g.append(f'<text x="{L + W / 2}" y="{height - 6}" fill="{INK2}" font-size="12" text-anchor="middle">'
             f"{html.escape(xlabel)}</text>")
    g.append(f'<text x="14" y="{T + H / 2}" fill="{INK2}" font-size="12" text-anchor="middle" '
             f'transform="rotate(-90 14 {T + H / 2})">{html.escape(ylabel)}</text>')
    if hline:
        g.append(f'<line x1="{L}" x2="{L + W}" y1="{sy(hline[0]):.1f}" y2="{sy(hline[0]):.1f}" '
                 f'stroke="{INK2}" stroke-dasharray="4 4"/><text x="{L + 4}" y="{sy(hline[0]) - 4:.1f}" '
                 f'fill="{INK2}" font-size="11">{html.escape(hline[1])}</text>')
    for n, b in (bands or {}).items():
        if b:
            up = " ".join(f"{sx(x):.1f},{sy(hi):.1f}" for x, _, hi in b)
            dn = " ".join(f"{sx(x):.1f},{sy(lo):.1f}" for x, lo, _ in reversed(b))
            g.append(f'<polygon points="{up} {dn}" fill="{col.get(n, BLUE)}" opacity="0.18"/>')
    labels = []
    for n in names:
        s = sorted(series[n])
        if not s:
            continue
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s)
        g.append(f'<polyline points="{d}" fill="none" stroke="{col[n]}" stroke-width="2" '
                 f'stroke-linejoin="round" stroke-linecap="round"/>')
        if markers or len(s) == 1:
            g += [f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{col[n]}" stroke="{SURFACE}" '
                  f'stroke-width="2"/>' for x, y in s]
        if len(names) > 1:
            labels.append([sy(s[-1][1]), n, col[n], s[-1][0]])
    labels.sort()
    for i in range(1, len(labels)):  # nudge end labels apart so they never overlap
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 14)
    for y, n, c, xl in labels:
        g.append(f'<text x="{sx(xl) + 6:.1f}" y="{y + 4:.1f}" fill="{INK2}" font-size="11">'
                 f'<tspan fill="{c}">●</tspan> {html.escape(n)}</text>')
    g.append(f'<line id="{uid}-x" x1="0" x2="0" y1="{T}" y2="{T + H}" stroke="{INK2}" '
             'stroke-width="1" visibility="hidden"/>')
    g.append(f'<rect x="{L}" y="{T}" width="{W}" height="{H}" fill="transparent" id="{uid}-hit"/>')
    data = {n: sorted(series[n]) for n in names}
    js = f"""<script>(function(){{
const D={json.dumps(data)},C={json.dumps(col)},hit=document.getElementById("{uid}-hit"),
ln=document.getElementById("{uid}-x"),tip=document.getElementById("{uid}-t");
const x0={x0},x1={x1},L={L},W={W},logx={str(logx).lower()};
hit.addEventListener("mousemove",e=>{{const r=hit.getBoundingClientRect(),f=(e.clientX-r.left)/r.width;
let xv=x0+f*(x1-x0); if(logx) xv=Math.pow(10,xv);
let rows=[],best=null;
for(const n in D){{let p=null,bd=1e99;for(const q of D[n]){{const d=Math.abs((logx?Math.log10(q[0]):q[0])-(logx?Math.log10(xv):xv));if(d<bd){{bd=d;p=q}}}}
if(p){{rows.push(`<span style="color:${{C[n]}}">●</span> ${{n}}: <b>${{(+p[1]).toPrecision(4)}}</b>`);best=p[0]}}}}
const px=L+((logx?Math.log10(best):best)-x0)/(x1-x0)*W;ln.setAttribute("x1",px);ln.setAttribute("x2",px);
ln.setAttribute("visibility","visible");tip.style.display="block";
tip.innerHTML=`{html.escape(xlabel)} = ${{(+best).toPrecision(4)}}<br>`+rows.join("<br>");
tip.style.left=(e.clientX-r.left+L+12)+"px";tip.style.top=(e.clientY-r.top)+"px";}});
hit.addEventListener("mouseleave",()=>{{ln.setAttribute("visibility","hidden");tip.style.display="none"}});
}})();</script>"""
    return (f'<div style="margin:6px 0"><div style="font-weight:600;margin:0 0 4px 2px">{html.escape(title)}</div>'
            f'<div style="position:relative;display:inline-block">'
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'style="max-width:100%;height:auto">{"".join(g)}</svg>'
            f'<div id="{uid}-t" style="display:none;position:absolute;pointer-events:none;background:{PAGE};'
            f'border:1px solid {AXIS};border-radius:4px;padding:6px 8px;font-size:12px;color:{INK};'
            f'white-space:nowrap;z-index:5"></div></div>{js}</div>')


def bars(items: list[tuple[str, float]], title: str, unit: str = "", color: str = BLUE,
         width: int = 520, fmt: str = "{:.2f}", colors: list[str] | None = None) -> str:
    """Horizontal bars, labelled with their values (few enough to label every one)."""
    if not items:
        return ""
    vmax = max(abs(v) for _, v in items) or 1
    has_neg = any(v < 0 for _, v in items)
    rows = []
    for i, (name, v) in enumerate(items):
        c = colors[i] if colors else color
        w = abs(v) / vmax * (45 if has_neg else 90)
        left = 50 - w if (has_neg and v < 0) else (50 if has_neg else 0)
        rows.append(
            f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0" title="{html.escape(name)}: '
            f'{fmt.format(v)}{unit}"><div style="width:190px;font-size:12px;color:{INK2};text-align:right">'
            f'{html.escape(name)}</div><div style="position:relative;flex:1;height:16px">'
            f'<div style="position:absolute;left:{left}%;width:{w}%;height:16px;background:{c};'
            f'border-radius:{"4px 0 0 4px" if (has_neg and v < 0) else "0 4px 4px 0"}"></div></div>'
            f'<div style="width:70px;font-size:12px;font-variant-numeric:tabular-nums">{fmt.format(v)}{unit}</div></div>')
    # a fixed width, not max-width: inside a flex row the empty bar track would shrink to nothing
    return (f'<div style="background:{SURFACE};padding:10px 12px;border-radius:6px;width:{width}px;max-width:100%;'
            f'box-sizing:border-box;margin:6px 0">'
            f'<div style="font-weight:600;margin-bottom:6px">{html.escape(title)}</div>{"".join(rows)}</div>')


def figure(fig) -> str:
    """A matplotlib figure as an inline PNG (for the plots SVG would make heavy)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=SURFACE)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" style="max-width:100%">'


def mpl_style():
    """Matplotlib in the same dark palette, for the few charts that stay PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES), "font.size": 10, "legend.frameon": False,
        "lines.linewidth": 2,
    })
    return plt


# ── players ─────────────────────────────────────────────────────────────────────

def slider(frames: list[str], captions: list[str] | None = None, title: str = "", interval_ms: int = 900) -> str:
    """Scrub or play through pre-rendered HTML frames."""
    uid = f"sl{_RUN}{next(_ids)}"
    captions = captions or [""] * len(frames)
    return f"""
<div style="background:{SURFACE};padding:12px;border-radius:6px;margin:6px 0;max-width:1000px">
  <div style="font-weight:600;margin-bottom:6px">{html.escape(title)}</div>
  <input type="range" id="{uid}-r" min="0" max="{len(frames) - 1}" value="0" style="width:320px">
  <button id="{uid}-b" style="margin-left:8px;padding:3px 12px;background:{BLUE};
    color:#fff;border:none;border-radius:4px;cursor:pointer">Play</button>
  <div id="{uid}-c" style="margin-top:6px;font-size:13px;min-height:18px;color:{INK2}"></div>
  <div id="{uid}-f" style="margin-top:8px"></div>
</div>
<script>
(function() {{
  const F = {json.dumps(frames)}, C = {json.dumps(captions)};
  const r = document.getElementById("{uid}-r"), b = document.getElementById("{uid}-b");
  let timer = null;
  function show() {{
    document.getElementById("{uid}-f").innerHTML = F[r.value];
    document.getElementById("{uid}-c").innerHTML = C[r.value];
  }}
  r.oninput = show;
  b.onclick = function() {{
    if (timer) {{ clearInterval(timer); timer = null; b.textContent = "Play"; return; }}
    if (+r.value >= F.length - 1) r.value = 0;
    b.textContent = "Pause";
    timer = setInterval(function() {{
      if (+r.value >= F.length - 1) {{ clearInterval(timer); timer = null; b.textContent = "Play"; return; }}
      r.value = +r.value + 1; show();
    }}, {interval_ms});
  }};
  show();
}})();
</script>"""


# ── live progress ───────────────────────────────────────────────────────────────

_live_title = ""


def set_live_title(title: str) -> None:
    global _live_title
    _live_title = title


def live(*parts: str) -> None:
    """Repaint the whole report (replace, never append: appending stacks a copy of the
    report per repaint). A no-op outside a Flyte task, and never fatal: a failed paint
    must not kill a training run."""
    try:
        import flyte.report
        flyte.report.replace(STYLE + _live_title + "".join(parts), do_flush=True)
    except Exception as exc:  # noqa: BLE001
        log.debug("live paint skipped: %s", exc)


def progress(label: str, frac: float) -> str:
    pct = max(0.0, min(1.0, frac)) * 100
    return (f'<div style="margin:8px 0;font-size:13px;color:{INK2}">{html.escape(label)}'
            f'<div style="background:{SURFACE};height:8px;border-radius:4px;max-width:520px;margin-top:4px">'
            f'<div style="background:{BLUE};height:8px;border-radius:4px;width:{pct:.1f}%"></div></div></div>')


# ── agents ──────────────────────────────────────────────────────────────────────

_STEP_STYLE = {
    "task": ("📋", "task", INK2), "think": ("🧠", "thinks", VIOLET), "say": ("💬", "says", INK2),
    "act": ("🔧", "acts", ORANGE), "observe": ("👁", "observes", AQUA), "answer": ("✅", "answers", GREEN),
    "note": ("📝", "note", YELLOW),
}


def step_card(step, max_chars: int = 1600) -> str:
    """One beat of the agent loop. `step` is a tinyagent.Step (or anything with the same
    fields)."""
    icon, verb, color = _STEP_STYLE.get(step.kind, ("•", step.kind, INK2))
    if step.kind == "act":
        args = ", ".join(f"{k}={json.dumps(v)}" for k, v in (step.args or {}).items())
        body = f'<code style="color:{ORANGE}">{html.escape(step.tool)}({html.escape(args)})</code>'
    elif step.kind == "think":
        t = step.text.strip()
        body = (f"<details><summary>{len(t):,} chars of thinking</summary>"
                f'<div style="white-space:pre-wrap;color:{INK2};font-size:12px">{html.escape(t[:6000])}</div></details>')
    else:
        t = step.text.strip()
        cut = f" … (+{len(t) - max_chars:,} chars)" if len(t) > max_chars else ""
        body = f'<div style="white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:12px">{html.escape(t[:max_chars])}{cut}</div>'
    meta = f'<span style="color:{MUTED};font-size:11px;margin-left:8px">turn {step.turn}</span>' if step.turn else ""
    return (f'<div style="display:flex;gap:10px;margin:4px 0;max-width:980px">'
            f'<div style="width:3px;background:{color};border-radius:2px;flex:none"></div>'
            f'<div style="flex:1;background:{SURFACE};border-radius:6px;padding:6px 10px;overflow-wrap:anywhere">'
            f'<div style="font-size:12px;color:{color};font-weight:600">{icon} {verb}'
            f'{" <code>" + html.escape(step.tool) + "</code>" if step.kind == "observe" and step.tool else ""}{meta}</div>'
            f"{body}</div></div>")


def trajectory(traj, title: str = "", open_: bool = True, max_steps: int = 80) -> str:
    """A whole run, step by step, with a summary line on top."""
    steps = traj.steps[:max_steps]
    more = f'<div style="color:{MUTED};font-size:12px">… {len(traj.steps) - max_steps} more steps</div>' \
        if len(traj.steps) > max_steps else ""
    summary = (f"{title + ' · ' if title else ''}{traj.turns} turns · {traj.tool_calls} tool calls · "
               f"{traj.completion_tokens:,} tokens out · {traj.seconds:.0f}s · ended: {traj.stopped}")
    return (f'<details {"open" if open_ else ""}><summary>{html.escape(summary)}</summary>'
            + "".join(step_card(s) for s in steps) + more + "</details>")


def heatmap(row_labels: list[str], col_labels: list[str], values: list[list[float | None]],
            title: str = "", vmin: float = 0.0, vmax: float = 1.0, fmt: str = "{:.0%}",
            color: str = GREEN, low: str = RED, tips: list[list[str]] | None = None,
            cell: int = 44) -> str:
    """A labelled grid of values; colour runs from `low` (vmin) to `color` (vmax)."""
    def bg(v):
        if v is None:
            return SURFACE
        f = 0.0 if vmax == vmin else max(0.0, min(1.0, (v - vmin) / (vmax - vmin)))
        return _mix(color, 0.15 + 0.75 * f) if f >= 0.5 else _mix(low, 0.15 + 0.75 * (1 - f))
    head = "".join(f'<th style="font-size:11px;color:{INK2};font-weight:500;padding:2px 4px;'
                   f'max-width:{cell * 2}px">{html.escape(c)}</th>' for c in col_labels)
    body = []
    for i, (lab, row_) in enumerate(zip(row_labels, values)):
        tds = []
        for j, v in enumerate(row_):
            tip = html.escape(tips[i][j]) if tips else ""
            txt = "" if v is None else fmt.format(v)
            tds.append(f'<td title="{tip}" style="background:{bg(v)};width:{cell}px;height:26px;text-align:center;'
                       f'font-size:12px;border-radius:3px;font-variant-numeric:tabular-nums">{txt}</td>')
        body.append(f'<tr><td style="font-size:12px;color:{INK2};padding-right:8px;white-space:nowrap">'
                    f'{html.escape(lab)}</td>{"".join(tds)}</tr>')
    t = f'<div style="font-weight:600;margin-bottom:6px">{html.escape(title)}</div>' if title else ""
    return (f'<div style="background:{SURFACE};padding:10px 12px;border-radius:6px;margin:6px 0;'
            f'display:inline-block;max-width:100%;overflow-x:auto">{t}'
            f'<table style="border-collapse:separate;border-spacing:3px"><tr><th></th>{head}</tr>'
            f'{"".join(body)}</table></div>')


def gantt(bars_: list[tuple[str, float, float, str]], title: str = "", width: int = 760,
          unit: str = "s") -> str:
    """Horizontal bars on a shared time axis: (label, start, end, colour). Shows what ran
    at the same time (sub-agents, tool calls)."""
    if not bars_:
        return ""
    t1 = max(b[2] for b in bars_) or 1
    rows = []
    for lab, a, b, c in bars_:
        left, w = a / t1 * 100, max(0.6, (b - a) / t1 * 100)
        rows.append(f'<div style="display:flex;align-items:center;gap:8px;margin:2px 0">'
                    f'<div style="width:200px;font-size:12px;color:{INK2};text-align:right;white-space:nowrap;'
                    f'overflow:hidden;text-overflow:ellipsis" title="{html.escape(lab)}">{html.escape(lab)}</div>'
                    f'<div style="position:relative;flex:1;height:14px;background:{PAGE};border-radius:3px">'
                    f'<div title="{html.escape(lab)}: {a:.1f}-{b:.1f}{unit}" style="position:absolute;left:{left:.2f}%;'
                    f'width:{w:.2f}%;height:14px;background:{c};border-radius:3px"></div></div></div>')
    t = f'<div style="font-weight:600;margin-bottom:6px">{html.escape(title)}</div>' if title else ""
    axis = (f'<div style="display:flex;justify-content:space-between;margin-left:208px;font-size:11px;'
            f'color:{MUTED}"><span>0</span><span>{t1 / 2:.0f}{unit}</span><span>{t1:.0f}{unit}</span></div>')
    return (f'<div style="background:{SURFACE};padding:10px 12px;border-radius:6px;margin:6px 0;'
            f'max-width:{width}px">{t}{"".join(rows)}{axis}</div>')


def tiles(items: list[tuple[str, str, str]]) -> str:
    """A row of stat tiles: (label, big value, small print)."""
    out = []
    for lab, val, sub in items:
        out.append(f'<div style="background:{SURFACE};border-radius:6px;padding:8px 14px;min-width:130px">'
                   f'<div style="font-size:12px;color:{INK2}">{html.escape(lab)}</div>'
                   f'<div style="font-size:22px;font-weight:650;font-variant-numeric:tabular-nums">{val}</div>'
                   f'<div style="font-size:11px;color:{MUTED}">{sub}</div></div>')
    return '<div class="row" style="gap:10px;margin:8px 0">' + "".join(out) + "</div>"


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def se_prop(p: float, n: int) -> float:
    """Standard error of a proportion: how much a rate measured on n tries can wobble."""
    import math
    return math.sqrt(max(p * (1 - p), 1e-12) / max(n, 1))


def gap_words(a: float, b: float, se: float, unit: str = "pts", scale: float = 100) -> str:
    """'a real gap' only when the difference is more than two standard errors."""
    d = (a - b) * scale
    if abs(a - b) > 2 * se:
        return f"a real gap ({d:+.0f} {unit}, more than 2 standard errors)"
    return f"inside the noise ({d:+.0f} {unit}, under 2 standard errors)"
