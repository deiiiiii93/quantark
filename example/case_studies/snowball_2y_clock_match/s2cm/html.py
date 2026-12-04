"""HTML report for the clock-match study (Bloomberg x Swiss, ``docs/UI_LANGUAGE.md``).

``render(data)`` turns the dict of ``measures.build`` into one self-contained page: a frozen
function bar + numbered menu (sticky, terminal-dark in both themes), a light/dark switcher
(``prefers-color-scheme`` default, ``localStorage`` override applied before first paint),
inline SVG charts styled by the CSS tokens with a hover layer, a table under every chart, true
minus signs and no negative zero. A statistic that is undefined renders as an en dash; a
missing input renders as an explicit note. Scaffolding follows the sibling
``snowball_2y_tail_stability/s2ts/html.py`` (copied, not imported).
"""

from __future__ import annotations

import html as _html
import math
from datetime import date
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from quantark.util.numerical import is_close, is_zero

from . import ARMS, IM_MULT, INPUT_SETS, NOTIONAL, RATE, TD_YEAR, CAL_YEAR, CONSTANT
from .measures import BIN_LABEL, BINS, DAY_TYPES

MINUS = "−"
ARM_NAME = {"cal": "CAL", "td": "TD"}
ARM_LONG = {"cal": "CAL · ACT/365", "td": "TD · SSE BUS/244"}
#: Fixed series slots: arms on s1/s2, a single gap series on s3.
ARM_COLOUR = {"cal": "var(--s1)", "td": "var(--s2)"}
GAP_COLOUR = "var(--s3)"
#: Trading days of the theta-strip PV chart (enough weekends to see the stair, few enough to see each step).
STRIP_CHART_DAYS = 20
SET_NAME = {"constant": "Constant inputs", "market": "Market inputs"}
SECTIONS = (("summary", "SUMMARY"), ("theta", "THETA"), ("pnl", "P&L STD"), ("pv", "PV · COUPON · P(KI)"),
            ("greeks", "Δ · Γ GAP"), ("fit", "INSTRUMENT FIT"), ("method", "METHOD"), ("open", "OPEN ITEMS"))
COMPONENT_LABEL = {"spot": "spot (note + hedge)", "theta": "note theta (−θ of the previous close)",
                   "note_rest": "note rest (market-input moves + higher order)", "hedge_rest": "hedge rest (basis)",
                   "cost": "cost", "total": "total daily P&L"}


# ---------------------------------------------------------------------------
# Formatting: true minus, never a negative zero, None -> en dash
# ---------------------------------------------------------------------------


def _m(text: str) -> str:
    return text.replace("-", MINUS)


def _ok(v: Any) -> bool:
    return v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _r(v: float, d: int) -> float:
    return round(float(v), d) + 0.0


def num(v: Any, d: int = 2) -> str:
    """Fixed decimals, true minus, ``–`` for an undefined value."""
    return "–" if not _ok(v) else _m(f"{_r(v, d):,.{d}f}")


def snum(v: Any, d: int = 2) -> str:
    """Explicitly signed (zero unsigned)."""
    if not _ok(v):
        return "–"
    v = _r(v, d)
    return _m(f"{v:,.{d}f}" if is_zero(v) else f"{v:+,.{d}f}")


def signed(v: Any, d: int = 2, unit: str = "") -> str:
    """Signed change, sign printed AND coloured."""
    if not _ok(v):
        return "–"
    v = _r(v, d)
    cls = "up" if v > 0 else "dn" if v < 0 else "flat"
    return f'<span class="{cls}">{snum(v, d)}{unit}</span>'


def sci(v: Any, d: int = 1) -> str:
    """Scientific notation for tiny magnitudes (refinement changes), true minus."""
    if not _ok(v):
        return "–"
    return "0" if is_zero(v) else _m(f"{float(v):.{d}e}")


def pct(v: Any, d: int = 2) -> str:
    return "–" if not _ok(v) else num(100.0 * v, d) + "%"


def esc(s: Any) -> str:
    return _html.escape(str(s))


def frac(a: Optional[int], b: Optional[int]) -> str:
    return "–" if a is None or b is None else f"{a}/{b}"


def inc_label(iso: str) -> str:
    """``2023-10-09`` -> ``23Q4``."""
    d = date.fromisoformat(iso)
    return f"{d.year % 100:02d}Q{(d.month - 1) // 3 + 1}"


# ---------------------------------------------------------------------------
# Charts (inline SVG, styled by CSS tokens)
# ---------------------------------------------------------------------------


def _nice_ticks(lo: float, hi: float, n: int = 5) -> List[float]:
    span = hi - lo
    raw = span / max(n, 1) if span > 0 else 1.0
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    ticks, t = [], math.floor(lo / step) * step
    while t <= hi + step * 1e-9:
        ticks.append(round(t, 10) + 0.0)
        t += step
    return ticks


def _legend(items: Sequence[Tuple[str, str]]) -> str:
    spans = "".join(f'<span><i style="border-top:3px solid {colour}"></i>{esc(name)}</span>' for name, colour in items)
    return f'<div class="legend">{spans}</div>'


def _svg(width: int, height: int, body: List[str], label: str) -> str:
    return (f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(label)}">'
            + "".join(body) + "</svg>")


def bars(cats: Sequence[str], series: Sequence[Tuple[str, str, Sequence[Any]]], *, yfmt: Callable[[float], str],
         tipfmt: Callable[[float], str], ylabel: str, xlabel: str, label: str, width: int = 760,
         height: int = 300) -> str:
    """Grouped bars from a zero baseline (signed values allowed). ``series``: [(name, colour, values)]."""
    left, right, top, bottom = 62, 16, 16, 46
    vals = [v for _, _, vs in series for v in vs if _ok(v)]
    hi = max(vals + [0.0])
    lo = min(vals + [0.0])
    if is_close(hi, lo):
        hi = 1.0
    span = hi - lo
    hi_p = hi + 0.08 * span if hi > 0 else 0.0      # an axis anchored at zero is not padded past zero
    lo_p = lo - 0.08 * span if lo < 0 else 0.0
    yt = _nice_ticks(lo_p, hi_p)
    ylo, yhi = min(yt[0], lo_p), max(yt[-1], hi_p)
    if lo >= 0:
        ylo, yt = 0.0, [t for t in yt if t >= 0]

    def Y(v: float) -> float:
        return top + (yhi - v) / (yhi - ylo) * (height - top - bottom)

    n, k = max(len(cats), 1), max(len(series), 1)
    slot = (width - left - right) / n
    gw = slot * 0.74
    bw = max((gw - 2 * (k - 1)) / k, 1.0)
    base = height - bottom
    body: List[str] = []
    for v in yt:
        body.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                    f'<text class="tick" x="{left - 8}" y="{Y(v) + 3.5:.1f}" text-anchor="end">{yfmt(v)}</text>')
    for i, cat in enumerate(cats):
        gx = left + slot * i + (slot - gw) / 2
        for j, (name, colour, vs) in enumerate(series):
            v = vs[i]
            if not _ok(v):
                continue
            y0, y1 = sorted((Y(v), Y(0.0)))
            tip = f"{name} · {cat} · {tipfmt(v)}"
            body.append(f'<rect class="bar" x="{gx + j * (bw + 2):.1f}" y="{y0:.1f}" width="{bw:.1f}" '
                        f'height="{max(y1 - y0, 0.5):.1f}" style="fill:{colour}" data-tip="{esc(tip)}" '
                        f'aria-label="{esc(tip)}"/>')
        body.append(f'<text class="tick" x="{left + slot * (i + 0.5):.1f}" y="{base + 18}" '
                    f'text-anchor="middle">{esc(cat)}</text>')
    body.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{base}" y2="{base}"/>')
    if ylo < 0:
        body.append(f'<line class="zero" x1="{left}" x2="{width - right}" y1="{Y(0.0):.1f}" y2="{Y(0.0):.1f}"/>')
    body.append(f'<text class="axlab" x="{left}" y="{height - 4}">{esc(xlabel)}</text>')
    body.append(f'<text class="axlab" x="6" y="12">{esc(ylabel)}</text>')
    legend = _legend([(name, colour) for name, colour, _ in series]) if len(series) > 1 else ""
    return legend + _svg(width, height, body, label)


def xy_chart(series: Sequence[Dict[str, Any]], *, xticks: Sequence[float], xfmt: Callable[[float], str],
             yfmt: Callable[[float], str], tipx: Callable[[float], str], tipy: Callable[[float], str], ylabel: str,
             xlabel: str, label: str, width: int = 760, height: int = 320, markers: bool = True) -> str:
    """Numeric-x line chart with ringed markers, a hover layer and end labels. ``series``: ``name, xs, ys, colour``."""
    left, right, top, bottom = 62, 56, 16, 42
    xs_all = [x for s in series for x in s["xs"]]
    ys = [y for s in series for y in s["ys"]]
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.08 or max(abs(hi), 1.0) * 0.05
    ylo, yhi = lo - pad, hi + pad
    yt = [t for t in _nice_ticks(ylo, yhi) if ylo <= t <= yhi]
    xlo, xhi = min(xs_all), max(xs_all)
    if is_close(xhi, xlo):
        xhi = xlo + 1.0

    def X(v: float) -> float:
        return left + (v - xlo) / (xhi - xlo) * (width - left - right)

    def Y(v: float) -> float:
        return top + (yhi - v) / (yhi - ylo) * (height - top - bottom)

    base = height - bottom
    body: List[str] = []
    for v in yt:
        body.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                    f'<text class="tick" x="{left - 8}" y="{Y(v) + 3.5:.1f}" text-anchor="end">{yfmt(v)}</text>')
    body.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{base}" y2="{base}"/>')
    for v in xticks:
        if xlo <= v <= xhi:
            body.append(f'<text class="tick" x="{X(v):.1f}" y="{base + 18}" text-anchor="middle">{xfmt(v)}</text>')
    body.append(f'<text class="axlab" x="{left}" y="{height - 4}">{esc(xlabel)}</text>')
    body.append(f'<text class="axlab" x="6" y="12">{esc(ylabel)}</text>')
    ends = sorted(((Y(s["ys"][-1]), s["name"]) for s in series), key=lambda t: t[0])
    placed: List[float] = []
    for y, name in ends:                       # nudge end labels apart
        y = max(y, placed[-1] + 12) if placed else y
        placed.append(y)
        body.append(f'<text class="dlab" x="{width - right + 6}" y="{y + 3.5:.1f}">{esc(name)}</text>')
    for s in reversed(series):
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(s["xs"], s["ys"]))
        body.append(f'<polyline class="ln" points="{pts}" style="stroke:{s["colour"]}"/>')
        if markers:
            for x, y in zip(s["xs"], s["ys"]):
                tip = f'{s["name"]} · {tipx(x)} · {tipy(y)}'
                body.append(f'<circle class="mk" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" style="fill:{s["colour"]}"/>'
                            f'<circle class="hit" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="8" data-tip="{esc(tip)}"/>')
    return _legend([(s["name"], s["colour"]) for s in series]) + _svg(width, height, body, label)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def table(headers: Sequence[str], rows: Sequence[Sequence[str]], note: str = "", text: bool = False) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    foot = f'<p class="note">{note}</p>' if note else ""
    cls = ' class="text"' if text else ""
    return f'<div class="scroll"><table{cls}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{foot}'


def figure(chart: str, title: str, caption: str) -> str:
    return f'<figure><figcaption><b>{esc(title)}</b><span>{esc(caption)}</span></figcaption>{chart}</figure>'


def section(no: int, sid: str, code: str, title: str, content: str) -> str:
    return (f'<section id="{sid}"><div class="rail"><div class="numeral">{no:02d}</div>'
            f'<div class="code">{esc(code)}</div><h2>{esc(title)}</h2></div><div class="body">{content}</div></section>')


def missing_note(text: str) -> str:
    return f'<p class="note missing">MISSING · {esc(text)}</p>'


def sub(text: str) -> str:
    return f'<h3 class="sub">{esc(text)}</h3>'


def points(items: Sequence[str], dim: bool = False) -> str:
    return f'<ul class="points{" dim" if dim else ""}">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def details(summary: str, content: str) -> str:
    return f'<details><summary>{esc(summary)}</summary>{content}</details>'


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _sets(data: Mapping[str, Any]) -> List[str]:
    return [s for s in INPUT_SETS if s in data["sets"]]


def _theta(data, s, arm, source="backtest"):
    return data["sets"][s]["theta"][source][arm]


def headline(data: Mapping[str, Any]) -> Tuple[str, str]:
    """(h1, answer paragraph), computed and descriptive only (no adoption rule)."""
    s = "constant"
    rc, rt = (_theta(data, s, a)["ratio"]["weekend"] for a in ARMS)
    if _ok(rc) and _ok(rt):
        h1 = (f"Across a weekend the calendar clock decays {num(rc, 2)}× a regular day's theta, "
              f"the trading clock {num(rt, 2)}×.")
    else:
        h1 = "Calendar clock vs trading clock on a fair-matched 2Y snowball."
    parts = []
    for s in _sets(data):
        p = data["sets"][s]["pnl"]
        g = data["sets"][s]["static"]["summary"]["pv_gap_bp"]
        if p["n_days"]:
            parts.append(f"<b>{esc(SET_NAME[s])}</b>: pooled daily hedged P&amp;L std CAL {num(p['pooled_std']['cal'])} "
                         f"vs TD {num(p['pooled_std']['td'])} bp (TD lower in {frac(p['n_td_lower'], p['n_paired'])} "
                         f"inceptions); inception PV gap CAL − TD {snum(g['mean'])} bp on average.")
        else:
            parts.append(f"<b>{esc(SET_NAME[s])}</b>: no backtest run yet; inception PV gap CAL − TD "
                         f"{snum(g['mean'])} bp on average.")
    return h1, " ".join(parts) + " Same note, same totals to the final fixing; only where drift, variance and discounting sit inside the life differs."


def section_summary(data: Mapping[str, Any]) -> str:
    rows = []

    def row(label: str, f: Callable[[str, str], str]):
        rows.append([esc(label)] + [f(s, a) for s in _sets(data) for a in ARMS])

    row("θ weekend / regular (backtest)", lambda s, a: num(_theta(data, s, a)["ratio"]["weekend"]))
    row("θ holiday / regular (backtest)", lambda s, a: num(_theta(data, s, a)["ratio"]["holiday"]))
    row("θ share on weekend+holiday steps", lambda s, a: pct(_theta(data, s, a)["share"]["theta"], 1))
    row("  … calendar-day share of those steps", lambda s, a: pct(_theta(data, s, a)["share"]["calendar_days"], 1))
    row("  … trading-day share of those steps", lambda s, a: pct(_theta(data, s, a)["share"]["trading_days"], 1))
    row("Pooled daily hedged P&L std (bp)", lambda s, a: num(data["sets"][s]["pnl"]["pooled_std"][a]))
    row("Terminal P&L mean, completed runs (bp)", lambda s, a: snum(data["sets"][s]["terminal"][a]["mean"]))
    row("Inception PV, mean (bp, holder)",
        lambda s, a: snum(_mean([r["pv_bp"][a] for r in data["sets"][s]["static"]["rows"]])))
    row("Own fair coupon, mean (% p.a.)",
        lambda s, a: pct(_mean([r["own_coupon"][a] for r in data["sets"][s]["static"]["rows"]]), 2))
    row("P(KI) at inception, mean", lambda s, a: pct(_mean([r["p_ki"][a] for r in data["sets"][s]["static"]["rows"]]), 2))
    head = ["Measure"] + [f"{SET_NAME[s].split()[0]} · {ARM_NAME[a]}" for s in _sets(data) for a in ARMS]
    gaps = []
    for s in _sets(data):
        d = data["sets"][s]
        gaps.append([esc(SET_NAME[s]), str(d["n_runs"]),
                     frac(d["pnl"]["n_td_lower"], d["pnl"]["n_paired"]), num(d["pnl"]["pooled_ratio"], 3),
                     num(d["pnl"]["diff_std"]), signed(d["static"]["summary"]["pv_gap_bp"]["mean"]),
                     signed(d["static"]["summary"]["coupon_gap_bp"]["mean"], 1),
                     signed(_scale(d["static"]["summary"]["p_ki_gap"]["mean"], 100.0), 3),
                     signed(d["greeks"]["all"]["delta_pct"]["mean"], 3), num(d["greeks"]["all"]["delta_pct"]["mean_abs"], 3)])
    return section(0, "summary", "SUMMARY", "Headline numbers",
                   '<p class="lead">The four focus items side by side, per input set and arm. Theta is holder side, '
                   "P&amp;L desk side (short the note), all in bp of the 10 mio CNY notional unless marked.</p>"
                   + table(head, rows)
                   + sub("Paired gaps")
                   + table(["Input set", "Runs", "TD std < CAL std", "Pooled std TD / CAL", "Std of daily TD − CAL",
                            "PV gap CAL − TD (bp)", "Coupon gap CAL − TD (bp p.a.)", "P(KI) gap CAL − TD (pp)",
                            "Δ gap TD − CAL (% ntl)", "|Δ gap| (% ntl)"], gaps,
                            note="PV, coupon and P(KI) gaps are inception (static stage) means over inceptions; "
                                 "Δ gap is the daily backtest mean over live closes."))


def _mean(xs: Sequence[Any]) -> Optional[float]:
    v = [x for x in xs if _ok(x)]
    return sum(v) / len(v) if v else None


def _scale(v: Any, k: float) -> Optional[float]:
    return v * k if _ok(v) else None


# ---------------------------------------------------------------------------
# 1 Theta by day type
# ---------------------------------------------------------------------------


def _theta_block(t: Mapping[str, Any], what: str, s: str) -> str:
    cats = list(DAY_TYPES)
    series = [(ARM_LONG[a], ARM_COLOUR[a], [t[a]["by_type"][c]["mean"] for c in cats]) for a in ARMS]
    if not any(t[a]["n"] for a in ARMS):
        return missing_note(f"{what}: no theta samples")
    chart = bars(cats, series, yfmt=lambda v: num(v, 1), tipfmt=lambda v: f"{num(v, 2)} bp", ylabel="MEAN θ PER STEP, BP",
                 xlabel="STEP TYPE (THE STEP θ ROLLS OVER)", label=f"Mean theta per step type, {what}, {s}")
    rows = []
    for a in ARMS:
        for c in cats:
            b = t[a]["by_type"][c]
            rows.append([ARM_NAME[a], c, str(b["n"]), num(b["mean"]), num(b["median"]), num(b["std"]),
                         num(t[a]["ratio"].get(c), 2) if c != "regular" else "1.00"])
    share = [[ARM_NAME[a], str(t[a]["n"]), num(t[a]["total_bp"], 1), pct(t[a]["share"]["theta"], 1),
              pct(t[a]["share"]["calendar_days"], 1), pct(t[a]["share"]["trading_days"], 1)] for a in ARMS]
    return (figure(chart, f"Mean θ per step · {what}", "holder side, bp of notional; CAL amber, TD blue")
            + table(["Arm", "Step", "n", "Mean bp", "Median bp", "Std bp", "× regular"], rows)
            + table(["Arm", "Steps", "Σθ bp", "θ share weekend+holiday", "Calendar-day share", "Trading-day share"],
                    share, note="Share of the summed θ that lands on weekend and holiday steps, against the share of "
                                "calendar days and of trading days those steps span. A clock that runs on calendar "
                                "days puts θ in proportion to calendar days; one on trading days, to trading days."))


def _pnl_by_type(p: Mapping[str, Any]) -> str:
    rows = [[ARM_NAME[a], c, str(p[a][c]["n"]), snum(p[a][c]["mean"]), num(p[a][c]["std"])]
            for a in ARMS for c in DAY_TYPES]
    return table(["Arm", "Step into the close", "n", "Mean desk P&L bp", "Std bp"], rows,
                 note="Daily desk P&L (days ≥ 1) filed under the step INTO each close. Theta is the holder's; the "
                      "desk, short the note, books −θ, so where θ lands the desk's P&L carries its sign flipped.")


def _strip_path(data: Mapping[str, Any]) -> str:
    paths = data.get("strip_paths") or {}
    if not paths:
        return missing_note("no theta strip in static.json (constant set)")
    inc = sorted(paths)[0]
    strip = paths[inc]
    days = [r["day"] for r in strip["cal"]][: STRIP_CHART_DAYS + 1]
    # x = trading-day index: a weekend is one step on this axis, so a clock that puts three
    # calendar days of decay into it shows a stair there
    series = [dict(name=ARM_NAME[a], colour=ARM_COLOUR[a], xs=list(range(len(days))),
                   ys=[r["pv"] / NOTIONAL * 1e4 for r in strip[a][: len(days)]]) for a in ARMS]
    mondays = [i for i, d in enumerate(days) if i and date.fromisoformat(d).weekday() == 0]
    chart = xy_chart(series, xticks=mondays, xfmt=lambda v: days[int(v)][5:],
                     yfmt=lambda v: num(v, 0), tipx=lambda v: f"{days[int(v)]} (day {int(v)})",
                     tipy=lambda v: f"{num(v, 2)} bp", ylabel="HOLDER PV, BP OF NOTIONAL",
                     xlabel="SSE TRADING DAYS FROM INCEPTION (TICKS ON MONDAYS)",
                     label=f"Theta strip PV path from {inc}")
    rows = []
    for rc, rt in zip(strip["cal"], strip["td"]):
        rows.append([rc["day"], rc["day_type"] or "inception", num(rc["pv"] / NOTIONAL * 1e4), num(rt["pv"] / NOTIONAL * 1e4),
                     num(_scale(rc["theta"], 1e4 / NOTIONAL)), num(_scale(rt["theta"], 1e4 / NOTIONAL))])
    tbl = table(["Day", "Step", "PV CAL bp", "PV TD bp", "θ CAL bp", "θ TD bp"], rows,
                note="Frozen spot S0 and frozen source quotes, re-matched on each day; one row per SSE trading day "
                     "before the first KO date.")
    return (figure(chart, f"Theta strip · inception {inc} · first {len(days) - 1} trading days",
                   "frozen spot and source quotes, x in trading days: the Friday → Monday step is three calendar "
                   "days on CAL, one trading day on TD")
            + details(f"Strip table, {len(rows)} trading days", tbl))


def section_theta(data: Mapping[str, Any]) -> str:
    parts = ['<p class="lead">True daily theta (D11b): for each live close, the PV change of a shadow lifecycle '
             "stepped to the next SSE trading day at frozen spot and frozen source quotes (re-matched there), holder "
             "side. Filed by the step it rolls over: regular (one calendar day), weekend (Friday → Monday) or "
             "holiday (any longer close).</p>"]
    for s in _sets(data):
        d = data["sets"][s]
        parts.append(sub(f"{SET_NAME[s]} · backtest, {d['n_runs']} runs"))
        parts.append(_theta_block(d["theta"]["backtest"], "backtest", s) if d["n_runs"] else
                     missing_note(f"no {s} runs"))
        if d["n_runs"]:
            parts.append(_pnl_by_type(d["pnl_by_type"]))
        if "strip" in d["theta"] and any(d["theta"]["strip"][a]["n"] for a in ARMS):
            parts.append(sub(f"{SET_NAME[s]} · static strip (D13), all inceptions"))
            parts.append(_theta_block(d["theta"]["strip"], "strip", s))
    parts.append(sub("The weekend staircase"))
    parts.append(_strip_path(data))
    return section(1, "theta", "THETA", "Theta across weekends and holidays", "".join(parts))


# ---------------------------------------------------------------------------
# 2 Daily hedged P&L std
# ---------------------------------------------------------------------------


def section_pnl(data: Mapping[str, Any]) -> str:
    parts = ['<p class="lead">Daily desk P&amp;L of the far-IM delta hedge on each clock, paired on the same path. '
             "Std is the sample std of the pooled daily P&amp;L (days ≥ 1, bp); the per-inception ratio is TD std / "
             "CAL std, below 1 means the trading clock hedged with less daily noise.</p>"]
    for s in _sets(data):
        d = data["sets"][s]
        p = d["pnl"]
        parts.append(sub(f"{SET_NAME[s]} · {d['n_runs']} runs, {p['n_days']} closes per arm"))
        if not d["n_runs"]:
            parts.append(missing_note(f"no {s} runs"))
            continue
        per = p["per_inception"]
        cats = [inc_label(r["inception"]) for r in per]
        chart = bars(cats, [(ARM_LONG[a], ARM_COLOUR[a], [r[f"std_{a}"] for r in per]) for a in ARMS],
                     yfmt=lambda v: num(v, 1), tipfmt=lambda v: f"{num(v, 2)} bp", ylabel="DAILY P&L STD, BP",
                     xlabel="INCEPTION", label=f"Daily hedged P&L std per inception, {s}")
        parts.append(figure(chart, "Daily hedged P&L std per inception", "paired on the same path; CAL amber, TD blue"))
        parts.append(table(["Inception", "Status", "Closes", "CAL std", "TD std", "TD / CAL", "Std TD − CAL"],
                           [[r["inception"], r["status"], str(r["n"]), num(r["std_cal"]), num(r["std_td"]),
                             num(r["ratio"], 3), num(r["diff_std"])] for r in per]))
        parts.append(table(["Pooled", "CAL", "TD", "TD / CAL", "TD lower", "Std of daily TD − CAL", "Mean TD − CAL"],
                           [["daily std bp", num(p["pooled_std"]["cal"]), num(p["pooled_std"]["td"]),
                             num(p["pooled_ratio"], 3), frac(p["n_td_lower"], p["n_paired"]), num(p["diff_std"]),
                             snum(p["diff_mean"], 3)]]))
        att = p["attribution"]
        parts.append(table(["Component (D11)", "CAL mean", "CAL std", "TD mean", "TD std"],
                           [[esc(COMPONENT_LABEL[k])] + [x for a in ARMS for x in (snum(att[a][k]["mean"], 3),
                                                                                   num(att[a][k]["std"]))]
                            for k in att["cal"]],
                           note="Desk side, bp per day. Spot = −(Δ·dS + ½Γ·dS²) on the note plus lots·200·dF/dS·dS "
                                "on the hedge. Note theta is −θ of the previous close, which already holds that step's "
                                "re-match of the arm's scalars at frozen source quotes; note rest = market-input moves "
                                "(and their re-match) + higher order; hedge rest is the futures basis."))
        tu = p["turnover"]
        parts.append(table(["Turnover", "Σ|lots| traded", "Lots per run", "Lots per close", "Σ cost bp", "Cost bp per run"],
                           [[ARM_NAME[a], num(tu[a]["lots"], 1), num(tu[a]["lots_per_run"], 2),
                             num(tu[a]["lots_per_day"], 3), num(tu[a]["cost_bp"], 2), num(tu[a]["cost_bp_per_run"], 2)]
                            for a in ARMS]))
        t = d["terminal"]
        if t["n_complete"]:
            parts.append(table(["Terminal (D15)", "Status", "End", "CAL bp", "TD bp", "TD − CAL bp"],
                               [[r["inception"], r["status"], r["end_day"] or "–", snum(r["cal"]), snum(r["td"]),
                                 signed(r["diff"])] for r in t["rows"]]
                               + [["mean", "", "", snum(t["cal"]["mean"]), snum(t["td"]["mean"]),
                                   signed(t["diff"]["mean"])],
                                  ["std", "", "", num(t["cal"]["std"]), num(t["td"]["std"]), num(t["diff"]["std"])]],
                               note=f"Σ daily desk P&amp;L from day 0 inclusive, completed runs only "
                                    f"({t['n_complete']} completed, {t['n_truncated']} truncated)."))
        else:
            parts.append(missing_note(f"terminal measure: no completed run yet ({t['n_truncated']} truncated runs "
                                      "count in the daily statistics only)"))
    return section(2, "pnl", "P&L STD", "Daily hedged P&L std", "".join(parts))


# ---------------------------------------------------------------------------
# 3 PV / fair coupon / P(KI)
# ---------------------------------------------------------------------------


def section_pv(data: Mapping[str, Any]) -> str:
    parts = ['<p class="lead">At inception (static stage): holder PV of both arms at the shared TD-solved coupon, '
             "each arm's own fair coupon and its event probabilities. The refinement columns show each arm's PV "
             "change from doubling the QUAD V2 mesh (cells_per_sd 2 → 4): a gap far above them is not "
             "discretisation.</p>"]
    for s in _sets(data):
        st = data["sets"][s]["static"]
        rows = st["rows"]
        parts.append(sub(f"{SET_NAME[s]} · {len(rows)} inceptions"))
        if not rows:
            parts.append(missing_note(f"no {s} cells in static.json"))
            continue
        chart = bars([inc_label(r["inception"]) for r in rows],
                     [("PV gap CAL − TD", GAP_COLOUR, [r["pv_gap_bp"] for r in rows])],
                     yfmt=lambda v: num(v, 0), tipfmt=lambda v: f"{snum(v, 2)} bp", ylabel="PV CAL − TD, BP",
                     xlabel="INCEPTION", label=f"Inception PV gap per inception, {s}")
        parts.append(figure(chart, "Inception PV gap CAL − TD", "holder side, bp of notional, at the shared coupon"))
        parts.append(table(
            ["Inception", "Coupon %", "PV CAL", "PV TD", "Gap", "Refine CAL", "Refine TD", "Own cpn CAL %",
             "Own cpn TD %", "Cpn gap bp", "P(KI) CAL", "P(KI) TD", "P(KO) CAL", "P(KO) TD", "Vega CAL", "Vega TD",
             "θ1d CAL", "θ1d TD"],
            [[r["inception"], pct(r["coupon"], 2), snum(r["pv_bp"]["cal"]), snum(r["pv_bp"]["td"]), signed(r["pv_gap_bp"]),
              sci(r["refine_bp"]["cal"]), sci(r["refine_bp"]["td"]), pct(r["own_coupon"]["cal"], 3),
              pct(r["own_coupon"]["td"], 3), signed(r["coupon_gap_bp"], 1), pct(r["p_ki"]["cal"], 2),
              pct(r["p_ki"]["td"], 2), pct(r["p_ko"]["cal"], 2), pct(r["p_ko"]["td"], 2), snum(r["vega_bp"]["cal"]),
              snum(r["vega_bp"]["td"]), snum(r["theta_1d_bp"]["cal"]), snum(r["theta_1d_bp"]["td"])] for r in rows],
            note="PV, refinement change, vega (per source-vol point, both arms re-matched) and one-day θ in bp of "
                 "notional, holder side. Coupon gap = own fair coupon CAL − TD in bp p.a. "
                 f"Largest |refinement change| {sci(st['max_abs_refine_bp'])} bp."))
        sm = st["summary"]
        parts.append(table(["Over inceptions", "Mean", "Median", "Std", "Mean |·|"],
                           [[lab, snum(sm[k]["mean"], 3), snum(sm[k]["median"], 3), num(sm[k]["std"], 3),
                             num(sm[k]["mean_abs"], 3)]
                            for lab, k in (("PV gap bp", "pv_gap_bp"), ("Coupon gap bp p.a.", "coupon_gap_bp"))]
                           + [[lab, snum(_scale(sm[k]["mean"], 100), 3), snum(_scale(sm[k]["median"], 100), 3),
                               num(_scale(sm[k]["std"], 100), 3), num(_scale(sm[k]["mean_abs"], 100), 3)]
                              for lab, k in (("P(KI) gap pp", "p_ki_gap"), ("P(KO) gap pp", "p_ko_gap"))]))
        dg = data["sets"][s]["daily_pv_gap"]
        if dg["pooled"]["n"]:
            parts.append(table(["Daily PV gap CAL − TD (backtest)", "Closes", "Mean bp", "Std bp", "Mean |·| bp"],
                               [[r["inception"], str(r["n"]), snum(r["mean"]), num(r["std"]), num(r["mean_abs"])]
                                for r in dg["per_inception"]]
                               + [["pooled", str(dg["pooled"]["n"]), snum(dg["pooled"]["mean"]), num(dg["pooled"]["std"]),
                                   num(dg["pooled"]["mean_abs"])]],
                               note="Holder PV gap on every live close of the backtest, same path and same coupon."))
        else:
            parts.append(missing_note(f"daily PV gap: no {s} runs"))
    return section(3, "pv", "PV · COUPON · P(KI)", "PV, fair coupon and P(KI) gaps", "".join(parts))


# ---------------------------------------------------------------------------
# 4 Delta / gamma gap
# ---------------------------------------------------------------------------


def section_greeks(data: Mapping[str, Any]) -> str:
    parts = ['<p class="lead">Daily gap TD − CAL on every live close of the backtest: cash delta as % of notional '
             "(Δ·S / notional), the IM lots each arm actually holds (dF/dS on each arm's clock included), and cash "
             "gamma as the change of cash delta for a 1% spot move (Γ·S²·1% / notional, %). Bins on S/S0 for notes "
             "not yet knocked in, plus the knocked-in bin (D12).</p>"]
    order = list(BINS) + ["all"]
    for s in _sets(data):
        g = data["sets"][s]["greeks"]
        parts.append(sub(f"{SET_NAME[s]} · {g['all']['n']} live closes"))
        if not g["all"]["n"]:
            parts.append(missing_note(f"no {s} runs"))
            continue
        chart = bars([BIN_LABEL[b] for b in order], [("Δ gap TD − CAL", GAP_COLOUR, [g[b]["delta_pct"]["mean"] for b in order])],
                     yfmt=lambda v: num(v, 2), tipfmt=lambda v: f"{snum(v, 3)}% of notional",
                     ylabel="MEAN CASH-Δ GAP, % NOTIONAL", xlabel="S / S0 BIN", label=f"Delta gap by moneyness, {s}")
        parts.append(figure(chart, "Mean cash-delta gap TD − CAL by moneyness", "empty bins are left blank"))
        parts.append(table(["Bin", "n", "Δ gap mean %", "Δ gap std %", "|Δ gap| %", "Lots gap mean", "|Lots gap|",
                            "Γ gap mean %/1%", "|Γ gap| %/1%"],
                           [[esc(BIN_LABEL[b]), str(g[b]["n"]), signed(g[b]["delta_pct"]["mean"], 3),
                             num(g[b]["delta_pct"]["std"], 3), num(g[b]["delta_pct"]["mean_abs"], 3),
                             snum(g[b]["lots"]["mean"], 3), num(g[b]["lots"]["mean_abs"], 3),
                             snum(g[b]["gamma_pct"]["mean"], 3), num(g[b]["gamma_pct"]["mean_abs"], 3)] for b in order],
                           note=f"One IM lot = {IM_MULT:g} CNY per index point."))
    return section(4, "greeks", "Δ · Γ GAP", "Delta and gamma gap by moneyness", "".join(parts))


# ---------------------------------------------------------------------------
# 5 Instrument fit
# ---------------------------------------------------------------------------


def section_fit(data: Mapping[str, Any]) -> str:
    parts = ['<p class="lead">Diagnostic (D16), not a clock effect: each arm reprices the far IM '
             "(S·exp((r<sub>a</sub> − q<sub>a</sub>)·T<sub>a</sub>(far)) − close) and the longest MO ATM straddle "
             "(Black on σ<sub>a</sub> and the arm's clock − settlement), in index points. Under constant inputs the "
             "quotes are not the market's, so the fit there measures the inputs, not the clock.</p>"]
    for s in _sets(data):
        f = data["sets"][s]["fit"]
        parts.append(sub(SET_NAME[s]))
        if not f["cal"]["far_fit"]["n"]:
            parts.append(missing_note(f"no {s} runs"))
            continue
        parts.append(table(["Arm", "Closes", "Far IM mean", "Far IM std", "Far IM |·|", "MO straddle mean",
                            "MO straddle std", "MO straddle |·|"],
                           [[ARM_NAME[a], str(f[a]["far_fit"]["n"]), snum(f[a]["far_fit"]["mean"]),
                             num(f[a]["far_fit"]["std"]), num(f[a]["far_fit"]["mean_abs"]), snum(f[a]["mo_fit"]["mean"]),
                             num(f[a]["mo_fit"]["std"]), num(f[a]["mo_fit"]["mean_abs"])] for a in ARMS]))
    return section(5, "fit", "INSTRUMENT FIT", "Instrument fit on each clock", "".join(parts))


# ---------------------------------------------------------------------------
# Method, open items
# ---------------------------------------------------------------------------


def section_method(data: Mapping[str, Any]) -> str:
    ep = data["meta"].get("engine_params") or {}
    rp = data["meta"].get("refined_params") or {}
    spec = [
        ("Note", f"Dated 2Y CSI 1000 (000852.SH) snowball, notional {NOTIONAL:,.0f} CNY: strike = KO reference = "
                 "inception close; KO 100% on the month anniversaries 3…24 rolled FOLLOWING on the SSE calendar; KI "
                 "75% on every SSE close; coupon = KO coupon = rebate, ACT/365 accrual (contract data, identical "
                 "cash on both arms); principal excluded. Quarterly inceptions."),
        ("CAL clock", "Engine axis ACT/365: T<sub>cal</sub>(d, x) = (x − d) / 365; r, q and σ quoted per calendar year."),
        ("TD clock", f"Engine axis SSE BUS/{TD_YEAR:g}: T<sub>td</sub>(d, x) = #SSE trading days in (d, x] / "
                     f"{TD_YEAR:g}; r, q (TRADING_YEAR quoting) and σ per trading year."),
        ("Fair match", "Every valuation day d, to the final fixing M: W = σ<sub>src</sub>²·T<sub>td</sub>(M), "
                       "R = r<sub>src</sub>·T<sub>cal</sub>(M), Q = q<sub>src</sub>·T<sub>cal</sub>(M); each arm a takes "
                       "σ<sub>a</sub> = √(W / T<sub>a</sub>(M)), r<sub>a</sub> = R / T<sub>a</sub>(M), "
                       "q<sub>a</sub> = Q / T<sub>a</sub>(M). Totals agree; only their placement inside the life differs."),
        ("Quotes (D3)", "Vol is quoted per trading year (desk / library convention), r and q per calendar year (cash "
                        "convention). So CAL r, q equal the source quotes and TD σ equals the source vol."),
        ("Input sets", f"Constant: σ {100 * CONSTANT.vol:g}% per trading year, q {100 * CONSTANT.q:g}%, r "
                       f"{100 * RATE:g}% per calendar year, every day. Market: r {100 * RATE:g}%; σ from the longest MO "
                       "ATM Black vol through total variance at the MO expiry; q = r − far-IM carry ln(F/S)/T<sub>cal</sub>."),
        ("Coupon", "One per inception and input set, solved to PV = 0 on TD and shared by both arms; each arm's own fair "
                   "coupon is reported beside it."),
        ("Engine", f"QUAD V2, flat BSM per arm per day; cells_per_sd {ep.get('cells_per_sd', '–')}, order "
                   f"{ep.get('order', '–')} (refined: cells_per_sd {rp.get('cells_per_sd', '–')})."),
        ("Greeks", "Δ, Γ: central ±1% spot bumps. Vega (static): source σ ±1 point, both arms re-matched. θ: shadow "
                   "lifecycle stepped to the next SSE trading day at frozen spot and frozen source quotes, re-matched "
                   "there (backtest D11b; static strip D13)."),
        ("Hedge", f"Desk short the note, long the far IM (longest listed, ≥ 7 days; roll the first day a longer one "
                  f"lists): lots = Δ / (dF/dS·{IM_MULT:g}), dF/dS = exp((r<sub>a</sub> − q<sub>a</sub>)·T<sub>a</sub>(far)) "
                  "on the arm's clock. Fractional lots, CFFEX close fills, 1 bp of traded notional, daily variation margin."),
        ("Daily P&L", "Desk: −(PV<sub>t</sub> − PV<sub>t−1</sub>) − cash<sub>t</sub> + fut_pnl<sub>t</sub> − cost<sub>t</sub>, "
                      "PV ex-cash; day 0 = −PV<sub>0</sub> − cost<sub>0</sub> (sold at zero premium). Two-leg "
                      "attribution: note spot + note θ + note rest; hedge spot + hedge rest."),
        ("Day types", "Step from the previous close: one calendar day regular; Friday → Monday weekend; anything "
                      "longer holiday. Moneyness bins on S/S0: [0.75, 0.80) near KI, [0.80, 0.95), [0.95, 1.00) near "
                      "KO, ≥ 1.00, knocked in."),
        ("Conventions", f"bp of the {NOTIONAL:,.0f} CNY notional; θ, PV, Δ, Γ holder side; P&amp;L desk side. Std = "
                        "sample std of pooled daily samples. Terminal (D15) = Σ daily P&amp;L from day 0 over completed "
                        f"runs only. Calendar year {CAL_YEAR:g} days."),
    ]
    dl = '<dl class="spec">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in spec) + "</dl>"
    return section(6, "method", "METHOD", "Setup, clocks and conventions",
                   f'<p class="lead">{data["meta"]["n_runs"]} run files, {len(data.get("static_cells", []))} static '
                   "cells.</p>" + dl)


def section_open(data: Mapping[str, Any]) -> str:
    meta = data["meta"]
    items = []
    if meta["missing"]:
        shown = ", ".join(meta["missing"][:30]) + (" …" if len(meta["missing"]) > 30 else "")
        items.append(f"<b>Missing runs ({len(meta['missing'])} of {meta['n_expected']}).</b> Not in the run directory, "
                     f"so not in any statistic: <code>{esc(shown)}</code>.")
    else:
        items.append(f"<b>Coverage.</b> All {meta['n_expected']} expected runs present.")
    st = "; ".join(f"{SET_NAME[s]}: " + (", ".join(f"{k} {v}" for k, v in sorted(meta["status"].get(s, {}).items()))
                                         or "none") for s in _sets(data))
    items.append(f"<b>Run endings.</b> {esc(st)}. Truncated runs (live at the data end) count in the daily "
                 "statistics only, not in the terminal measure.")
    items += [
        "<b>Overlapping inceptions.</b> Quarterly 2Y notes share most of their calendar, so per-inception counts "
        "overstate the independent evidence.",
        "<b>Unhedged vega and carry.</b> Only delta is hedged; vega and carry P&amp;L from market-input moves sit in "
        "note rest on both arms.",
        "<b>Re-matching is part of the effect.</b> Each day both arms' scalars are re-matched to the remaining life, "
        "so they move whenever the clock ratio to the final fixing changes (CAL σ, r, q; TD σ, r, q and dF/dS). At "
        "frozen source quotes that move is inside θ (backtest and strip); with moving quotes it is in note rest.",
        "<b>Roll days and limit-locked closes</b> make single-day outliers common to both arms; they are reported, "
        "not removed.",
        "<b>Calendar.</b> The 2027–28 SSE holidays in the bundled calendar are projected. KO anniversaries are rolled "
        "on the study's own trading-day table because the library FOLLOWING search stops after 10 days, shorter than "
        "a Spring Festival close (library open item).",
        "<b>API migration.</b> Built on the 0.18.1 market classes; the 0.19.0 params redesign migrates this study.",
    ]
    return section(7, "open", "OPEN ITEMS", "Open items and caveats", points(items, dim=True))


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def masthead(data: Mapping[str, Any]) -> Tuple[str, str]:
    meta = data["meta"]
    h1, answer = headline(data)

    def pair(f: Callable[[str], Any], d: int = 2) -> str:
        return f"{num(f('cal'), d)}<small>CAL</small> {num(f('td'), d)}<small>TD</small>"

    con = data["sets"].get("constant")
    mkt = data["sets"].get("market")
    kpis = [
        (f"{meta['n_runs']}<small>/{meta['n_expected']}</small>", "Runs found / expected"),
        (pair(lambda a: con["theta"]["backtest"][a]["ratio"]["weekend"]) if con else "–",
         "Weekend θ ÷ regular θ · constant"),
        (pair(lambda a: mkt["pnl"]["pooled_std"][a], 1) if mkt else "–", "Daily hedged std, bp · market"),
        (snum(con["static"]["summary"]["pv_gap_bp"]["mean"], 1) + "<small>BP</small>" if con else "–",
         "Inception PV gap CAL − TD · constant"),
    ]
    tiles = "".join(f'<div class="kpi"><div class="kv">{v}</div><div class="kl">{esc(lab)}</div></div>' for v, lab in kpis)
    nav = "".join(f'<a href="#{sid}"><b>{i})</b> {esc(lab)}</a>' for i, (sid, lab) in enumerate(SECTIONS))
    chrome = f"""
<div class="top">
<header class="fbar">
  <span class="brand">QUANTARK</span><span class="cmd">SNBL CLK &lt;GO&gt;</span>
  <span class="fld">STUDY <b>snowball_2y_clock_match</b></span><span class="fld">UL <b>000852.SH</b></span>
  <span class="fld">CLOCKS <b>ACT/365 · BUS/{TD_YEAR:g}</b></span><span class="fld">ENGINE <b>QUAD V2</b></span>
  <span class="fld date">{esc(meta.get("last_day") or "")}</span>
  <button class="theme" id="theme" type="button" aria-label="Switch colour theme">◐ <b>LIGHT</b></button>
</header>
<nav class="menu" id="menu">{nav}</nav>
</div>
"""
    hero = f"""
<div class="hero">
  <div class="kicker">SNOWBALL · 2Y · CALENDAR VS TRADING CLOCK</div>
  <h1>{esc(h1)}</h1>
  <p class="answer">{answer}</p>
</div>
<div class="kpis">{tiles}</div>
"""
    return chrome, hero


CSS = """
:root{
  --bg:#000;--panel:#0b0b0b;--line:#262626;--hair:#1a1a1a;--row:#141414;
  --ink:#e8e6df;--ink-2:#a3a199;--ink-3:#6f6d66;
  --amber:#ffa028;--amber-dim:#b37018;
  --up:#3ecf6e;--dn:#ff5a4f;
  --s1:#d07a00;--s2:#2b95cf;--s3:#e0569b;
  color-scheme:dark}
@media (prefers-color-scheme: light){:root:not([data-theme="dark"]){
  --bg:#f4f2ec;--panel:#ebe8e0;--line:#cbc7bb;--hair:#dedad0;--row:#e8e4da;
  --ink:#111110;--ink-2:#46443e;--ink-3:#77746b;
  --amber:#b35a00;--amber-dim:#9a5b10;
  --up:#13803a;--dn:#c42b20;
  --s1:#c46a00;--s2:#1f7fc0;--s3:#d0457f;
  color-scheme:light}}
:root[data-theme="light"]{
  --bg:#f4f2ec;--panel:#ebe8e0;--line:#cbc7bb;--hair:#dedad0;--row:#e8e4da;
  --ink:#111110;--ink-2:#46443e;--ink-3:#77746b;
  --amber:#b35a00;--amber-dim:#9a5b10;
  --up:#13803a;--dn:#c42b20;
  --s1:#c46a00;--s2:#1f7fc0;--s3:#d0457f;
  color-scheme:light}
:root{
  --bar:#000;--bar-2:#0d0d0d;--bar-line:#2a2a2a;--bar-ink:#e8e6df;--bar-ink-2:#a3a199;--bar-ink-3:#77756e;
  --bar-amber:#ffa028;
  --sans:"Helvetica Neue",Helvetica,Inter,Arial,sans-serif;
  --mono:"SF Mono","JetBrains Mono","IBM Plex Mono",Menlo,Consolas,monospace}
*{box-sizing:border-box}
html{background:var(--bg);scroll-padding-top:84px}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 var(--sans);-webkit-font-smoothing:antialiased}
code{font:0.88em var(--mono);color:var(--amber);word-break:break-all}
a{color:inherit;text-decoration:none}

.top{position: sticky;top:0;z-index:5;background:var(--bar)}
.fbar{display:flex;flex-wrap:wrap;align-items:stretch;gap:0;background:var(--bar);
  border-bottom:1px solid var(--bar-amber);font:12px/1 var(--mono);letter-spacing:.04em}
.fbar>span{padding:9px 12px;border-right:1px solid var(--bar-line);white-space:nowrap;display:flex;align-items:center}
.brand{color:#000;background:var(--bar-amber);font-weight:700}
.cmd{color:var(--bar-amber);font-weight:700}
.fld{color:var(--bar-ink-3)}.fld b{color:var(--bar-ink);font-weight:500;margin-left:6px}
.fld.date{margin-left:auto;color:var(--bar-ink-2)}
.theme{font:12px/1 var(--mono);letter-spacing:.06em;color:var(--bar-ink-2);background:transparent;border:0;
  padding:9px 14px;cursor:pointer}
.theme b{color:var(--bar-amber);font-weight:600}
.theme:hover{background:var(--bar-amber);color:#000}.theme:hover b{color:#000}
.theme:focus-visible,.menu a:focus-visible{outline:1px solid var(--bar-amber);outline-offset:-1px}
.menu{display:flex;flex-wrap:wrap;gap:0;border-bottom:1px solid var(--bar-line);font:11px/1 var(--mono);
  letter-spacing:.06em;background:var(--bar-2)}
.menu a{padding:9px 14px;color:var(--bar-ink-2);border-right:1px solid var(--bar-line)}
.menu a b{color:var(--bar-amber);font-weight:500}
.menu a:hover,.menu a.on{background:var(--bar-amber);color:#000}.menu a:hover b,.menu a.on b{color:#000}

main{max-width:1180px;margin:0 auto;padding:0 32px 96px}
.hero{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:24px;padding:72px 0 40px;border-bottom:1px solid var(--line)}
.kicker{grid-column:1/4;font:11px/1.4 var(--mono);letter-spacing:.14em;color:var(--amber);padding-top:12px}
.hero h1{grid-column:4/13;margin:0;font:700 clamp(28px,3.8vw,46px)/1.08 var(--sans);letter-spacing:-.025em}
.answer{grid-column:4/12;margin:28px 0 0;font-size:17px;line-height:1.5;color:var(--ink-2)}
.answer b{color:var(--ink);font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-bottom:1px solid var(--line)}
.kpi{padding:22px 20px 22px 0;border-right:1px solid var(--line)}
.kpi+.kpi{padding-left:20px}.kpi:last-child{border-right:0}
.kv{font:600 clamp(22px,2.8vw,34px)/1 var(--mono);letter-spacing:-.02em;color:var(--ink)}
.kv small{font-size:11px;margin:0 8px 0 4px;color:var(--ink-3);letter-spacing:.08em}
.kl{margin-top:10px;font:11px/1.4 var(--mono);letter-spacing:.06em;color:var(--ink-2);text-transform:uppercase}

section{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:24px;padding:56px 0;border-bottom:1px solid var(--line)}
.rail{grid-column:1/4}
.numeral{font:700 88px/0.85 var(--sans);letter-spacing:-.05em;color:var(--amber)}
.code{margin-top:18px;font:11px/1 var(--mono);letter-spacing:.16em;color:var(--ink-3)}
.rail h2{margin:8px 0 0;font:700 22px/1.2 var(--sans);letter-spacing:-.01em}
.body{grid-column:4/13;min-width:0}
.lead{margin:0 0 28px;font-size:16px;max-width:72ch}
.body p{max-width:76ch}
h3.sub{margin:40px 0 8px;font:11px/1.3 var(--mono);letter-spacing:.16em;color:var(--amber);text-transform:uppercase;
  border-top:1px solid var(--line);padding-top:12px}

dl.spec{display:grid;grid-template-columns:160px minmax(0,1fr);margin:0 0 24px;border-top:1px solid var(--line)}
dl.spec dt,dl.spec dd{margin:0;padding:10px 0;border-bottom:1px solid var(--hair)}
dl.spec dt{font:11px/1.6 var(--mono);letter-spacing:.1em;color:var(--amber);text-transform:uppercase}

.scroll{overflow-x:auto;margin:10px 0}
table{border-collapse:collapse;width:100%;font:12.5px/1.3 var(--mono);font-variant-numeric:tabular-nums}
th{padding:8px 12px 8px 0;text-align:right;font-weight:500;font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;
  color:var(--amber-dim);border-bottom:1px solid var(--amber-dim);white-space:nowrap}
td{padding:6px 12px 6px 0;text-align:right;border-bottom:1px solid var(--hair);white-space:nowrap}
th:first-child,td:first-child,table.text th,table.text td{text-align:left}
tbody tr:hover td{background:var(--row)}
.up{color:var(--up)}.dn{color:var(--dn)}.flat{color:var(--ink-2)}.dim{color:var(--ink-3)}
.note{margin:6px 0 0;font:11px/1.5 var(--mono);color:var(--ink-3);max-width:none}
.note.missing{color:var(--amber)}
details{margin:10px 0}
details summary{cursor:pointer;font:11px/1.4 var(--mono);letter-spacing:.1em;color:var(--ink-2);text-transform:uppercase}
details summary:hover{color:var(--amber)}

figure{margin:20px 0 0;padding-top:4px}
figcaption{display:flex;flex-wrap:wrap;gap:4px 16px;align-items:baseline;margin-bottom:10px}
figcaption b{font:600 13px/1.3 var(--sans)}
figcaption span{font:11px/1.3 var(--mono);color:var(--ink-3)}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;font:11px/1 var(--mono);color:var(--ink-2);margin:2px 0 6px}
.legend i{display:inline-block;width:16px;height:0;margin-right:7px;vertical-align:middle}
svg.chart{width:100%;height:auto;display:block;overflow:visible}
.chart .grid{stroke:var(--hair);stroke-width:1}
.chart .axis{stroke:var(--line);stroke-width:1}
.chart .zero{stroke:var(--ink-3);stroke-width:1}
.chart .tick{font:10.5px var(--mono);fill:var(--ink-3)}
.chart .axlab{font:9.5px var(--mono);letter-spacing:.1em;fill:var(--ink-3)}
.chart .ln{fill:none;stroke-width:2;stroke-linejoin:round}
.chart .mk{stroke:var(--bg);stroke-width:2;pointer-events:none}
.chart .hit{fill:transparent;cursor:crosshair}
.chart .bar{cursor:crosshair}.chart .bar:hover{stroke:var(--ink);stroke-width:1.5}
.chart .dlab{font:11px var(--mono);fill:var(--ink-2)}
.tip{position:fixed;z-index:10;pointer-events:none;padding:6px 9px;background:var(--panel);border:1px solid var(--amber);
  color:var(--ink);font:11.5px/1.3 var(--mono);white-space:nowrap;display:none}

ul.points{padding:0;list-style:none;margin:0;max-width:80ch}
ul.points li{padding:10px 0 10px 18px;border-top:1px solid var(--hair);position:relative}
ul.points li::before{content:"";position:absolute;left:0;top:19px;width:8px;height:2px;background:var(--amber)}
ul.points li b{color:var(--ink);font-weight:600}
ul.points.dim li{color:var(--ink-2)}
footer{padding:24px 0;font:11px/1.5 var(--mono);color:var(--ink-3);letter-spacing:.04em}

@media (max-width:820px){
  main{padding:0 16px 64px}
  .hero,section{grid-template-columns:minmax(0,1fr)}
  .kicker,.hero h1,.answer,.rail,.body{grid-column:1/-1}
  .rail{margin-bottom:20px}.numeral{font-size:56px}
  .kpis{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.kpi:nth-child(2){border-right:0}
  .kpi:nth-child(3){padding-left:0}.kpi:nth-child(n+3){border-top:1px solid var(--line)}
  dl.spec{grid-template-columns:minmax(0,1fr)}dl.spec dt{border-bottom:0;padding-bottom:0}
  .fld{display:none}
  .menu{flex-wrap:nowrap;overflow-x:auto;scrollbar-width:none}.menu a{white-space:nowrap}
}
"""

THEME_INIT_JS = """<script>
try{const t=localStorage.getItem('qa-theme');if(t==='light'||t==='dark')document.documentElement.dataset.theme=t}catch(e){}
</script>"""

PAGE_JS = """<div class="tip" id="tip"></div><script>
(()=>{
const root=document.documentElement,btn=document.getElementById('theme'),os=matchMedia('(prefers-color-scheme: light)');
const current=()=>root.dataset.theme||(os.matches?'light':'dark');
const label=()=>{btn.querySelector('b').textContent=current()==='dark'?'LIGHT':'DARK'};
btn.addEventListener('click',()=>{const next=current()==='dark'?'light':'dark';root.dataset.theme=next;
  try{localStorage.setItem('qa-theme',next)}catch(e){}label()});
os.addEventListener('change',label);label();

const t=document.getElementById('tip');
document.addEventListener('pointermove',e=>{const s=e.target.closest&&e.target.closest('[data-tip]');
  if(!s){t.style.display='none';return}t.textContent=s.dataset.tip;t.style.display='block';
  const w=t.offsetWidth;t.style.left=Math.min(e.clientX+14,innerWidth-w-8)+'px';t.style.top=(e.clientY+14)+'px'});

const links=[...document.querySelectorAll('#menu a')];
const io=new IntersectionObserver(es=>es.forEach(en=>{if(!en.isIntersecting)return;
  links.forEach(a=>a.classList.toggle('on',a.getAttribute('href')==='#'+en.target.id))}),
  {rootMargin:'-90px 0px -70% 0px'});
document.querySelectorAll('section[id]').forEach(s=>io.observe(s));
})();
</script>"""


def render(data: Mapping[str, Any]) -> str:
    """One self-contained HTML page from ``measures.build`` output."""
    chrome, hero = masthead(data)
    content = (hero + section_summary(data) + section_theta(data) + section_pnl(data) + section_pv(data)
               + section_greeks(data) + section_fit(data) + section_method(data) + section_open(data)
               + "<footer>QUANTARK · example/case_studies/snowball_2y_clock_match · 01_data → 02_static → "
                 "03_backtest → 04_report · exchange closes and settlements only, no desk data</footer>")
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>2Y snowball · calendar vs trading clock</title>{THEME_INIT_JS}<style>{CSS}</style></head>"
            f"<body>{chrome}<main>{content}</main>{PAGE_JS}</body></html>\n")
