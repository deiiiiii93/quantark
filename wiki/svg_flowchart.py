#!/usr/bin/env python3
"""Zero-dependency, theme-aware inline SVG renderer for Mermaid flowcharts.

Parses `flowchart TD` / `flowchart LR` blocks (with optional `subgraph ... end`,
multi-line node labels using `\\n`, and `A --> B --> C` edge chains) and emits
clean Bloomberg x Swiss inline SVG using CSS custom properties so the diagram
automatically repaints on Light/Dark theme switches and works 100% offline.
"""

from __future__ import annotations

import html
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field


@dataclass
class FlowNode:
    node_id: str
    lines: list[str]
    subgraph: str | None = None
    layer: int = 0
    order: int = 0
    x: float = 0.0
    y: float = 0.0
    w: float = 160.0
    h: float = 48.0


@dataclass
class SubgraphSpec:
    sg_id: str
    title: str
    node_ids: list[str] = field(default_factory=list)


def _wrap_lines(raw_label: str, max_chars: int = 34) -> list[str]:
    out: list[str] = []
    for seg in raw_label.replace("\\n", "\n").splitlines():
        seg = seg.strip()
        if not seg:
            continue
        if len(seg) <= max_chars:
            out.append(seg)
        else:
            words = seg.split()
            cur = ""
            for w in words:
                if cur and len(cur) + 1 + len(w) > max_chars:
                    out.append(cur)
                    cur = w
                else:
                    cur = f"{cur} {w}".strip()
            if cur:
                out.append(cur)
    return out or [raw_label]


def _parse_node_token(token: str) -> tuple[str, list[str] | None]:
    token = token.strip()
    m = re.match(r'^([A-Za-z0-9_]+)\s*\["(.*)"\]$', token)
    if m:
        return m.group(1), _wrap_lines(m.group(2))
    m = re.match(r"^([A-Za-z0-9_]+)\s*\[(.*)\]$", token)
    if m:
        return m.group(1), _wrap_lines(m.group(2).strip('"'))
    m = re.match(r"^([A-Za-z0-9_]+)$", token)
    if m:
        return m.group(1), None
    return token, None


def render_mermaid_svg(src: str, diagram_id: str = "diag") -> str:
    """Parse Mermaid flowchart source and return a self-contained inline <svg>."""
    lines = [ln.strip() for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("%%")]
    if not lines:
        return ""

    direction = "LR"
    m_dir = re.match(r"^(?:flowchart|graph)\s+(TD|TB|LR|RL|BT)", lines[0], re.I)
    if m_dir:
        d = m_dir.group(1).upper()
        direction = "TD" if d in ("TD", "TB", "BT") else "LR"
        lines = lines[1:]

    nodes: dict[str, FlowNode] = {}
    node_order: list[str] = []
    edges: list[tuple[str, str]] = []
    subgraphs: dict[str, SubgraphSpec] = {}
    sg_order: list[str] = []
    current_sg: str | None = None

    def ensure_node(nid: str, label_lines: list[str] | None) -> None:
        if nid not in nodes:
            nodes[nid] = FlowNode(
                node_id=nid,
                lines=label_lines or [nid],
                subgraph=current_sg,
            )
            node_order.append(nid)
            if current_sg and nid not in subgraphs[current_sg].node_ids:
                subgraphs[current_sg].node_ids.append(nid)
        else:
            if label_lines:
                nodes[nid].lines = label_lines
            if current_sg and nodes[nid].subgraph is None:
                nodes[nid].subgraph = current_sg
                if nid not in subgraphs[current_sg].node_ids:
                    subgraphs[current_sg].node_ids.append(nid)

    for ln in lines:
        if ln == "end":
            current_sg = None
            continue
        m_sg = re.match(r'^subgraph\s+([A-Za-z0-9_]+)(?:\s*\["(.*)"\])?', ln)
        if m_sg:
            sg_id = m_sg.group(1)
            sg_title = m_sg.group(2) or sg_id
            current_sg = sg_id
            if sg_id not in subgraphs:
                subgraphs[sg_id] = SubgraphSpec(sg_id=sg_id, title=sg_title)
                sg_order.append(sg_id)
            continue

        if "-->" in ln:
            parts = [p.strip() for p in ln.split("-->")]
            prev_id: str | None = None
            for part in parts:
                nid, lbl = _parse_node_token(part)
                ensure_node(nid, lbl)
                if prev_id is not None:
                    edges.append((prev_id, nid))
                prev_id = nid
            continue

        nid, lbl = _parse_node_token(ln)
        if nid:
            ensure_node(nid, lbl)

    if not nodes:
        return ""

    # Measure each node box
    char_w = 6.9
    line_h = 15.5
    pad_x = 14.0
    pad_y = 10.0
    for nd in nodes.values():
        max_len = max((len(l) for l in nd.lines), default=4)
        nd.w = max(130.0, min(280.0, max_len * char_w + pad_x * 2))
        nd.h = max(40.0, len(nd.lines) * line_h + pad_y * 2)

    # Topological longest-path layering
    adj: dict[str, list[str]] = defaultdict(list)
    indeg: dict[str, int] = {nid: 0 for nid in node_order}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] = indeg.get(v, 0) + 1

    layer_of: dict[str, int] = {nid: 0 for nid in node_order}
    q = deque([nid for nid in node_order if indeg[nid] == 0])
    visited: set[str] = set()
    while q:
        u = q.popleft()
        visited.add(u)
        for v in adj[u]:
            layer_of[v] = max(layer_of[v], layer_of[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    for nid, nd in nodes.items():
        nd.layer = layer_of[nid]

    # Layout: subgraph-banded TD vs layered LR
    outer_pad = 24.0
    sg_rects: list[tuple[str, float, float, float, float]] = []

    if direction == "TD" and sg_order:
        # Place each subgraph as a crisp horizontal band stacked top-to-bottom
        gap_x = 22.0
        gap_y = 26.0
        sg_pad_x = 18.0
        sg_pad_top = 34.0
        sg_pad_bot = 18.0
        sg_gap = 28.0

        cursor_y = outer_pad
        max_right = 0.0

        for sg_id in sg_order:
            sg = subgraphs[sg_id]
            sg_nodes = [nodes[nid] for nid in sg.node_ids if nid in nodes]
            if not sg_nodes:
                continue
            # Group by relative layer inside subgraph
            min_l = min(nd.layer for nd in sg_nodes)
            by_l: dict[int, list[FlowNode]] = defaultdict(list)
            for nd in sg_nodes:
                by_l[nd.layer - min_l].append(nd)

            row_y = cursor_y + sg_pad_top
            sg_max_w = 0.0
            for l_idx in sorted(by_l.keys()):
                row = by_l[l_idx]
                row_x = outer_pad + sg_pad_x
                row_h = max(nd.h for nd in row)
                for nd in row:
                    nd.x = row_x
                    nd.y = row_y + (row_h - nd.h) / 2.0
                    row_x += nd.w + gap_x
                row_w = row_x - gap_x - (outer_pad + sg_pad_x)
                sg_max_w = max(sg_max_w, row_w)
                row_y += row_h + gap_y

            sg_w = sg_max_w + sg_pad_x * 2
            sg_h = (row_y - gap_y) - cursor_y + sg_pad_bot
            sg_rects.append((sg.title, outer_pad, cursor_y, sg_w, sg_h))
            max_right = max(max_right, outer_pad + sg_w)
            cursor_y += sg_h + sg_gap

        # Equalize subgraph widths so the Swiss grid aligns cleanly
        uniform_w = max_right - outer_pad
        sg_rects = [(t, x, y, uniform_w, h) for (t, x, y, _, h) in sg_rects]
        svg_w = outer_pad * 2 + uniform_w
        svg_h = cursor_y - sg_gap + outer_pad
    else:
        # Layered LR (or non-subgraph TD)
        by_layer: dict[int, list[FlowNode]] = defaultdict(list)
        for nid in node_order:
            by_layer[nodes[nid].layer].append(nodes[nid])

        gap_main = 46.0
        gap_cross = 18.0

        if direction == "LR":
            col_widths = {l: max(nd.w for nd in ns) for l, ns in by_layer.items()}
            col_heights = {
                l: sum(nd.h for nd in ns) + gap_cross * max(0, len(ns) - 1)
                for l, ns in by_layer.items()
            }
            max_h = max(col_heights.values(), default=80.0)

            cur_x = outer_pad
            for l in sorted(by_layer.keys()):
                ns = by_layer[l]
                col_w = col_widths[l]
                cur_y = outer_pad + (max_h - col_heights[l]) / 2.0
                for nd in ns:
                    nd.x = cur_x + (col_w - nd.w) / 2.0
                    nd.y = cur_y
                    cur_y += nd.h + gap_cross
                cur_x += col_w + gap_main

            svg_w = cur_x - gap_main + outer_pad
            svg_h = max_h + outer_pad * 2
        else:
            row_heights = {l: max(nd.h for nd in ns) for l, ns in by_layer.items()}
            row_widths = {
                l: sum(nd.w for nd in ns) + gap_cross * max(0, len(ns) - 1)
                for l, ns in by_layer.items()
            }
            max_w = max(row_widths.values(), default=200.0)

            cur_y = outer_pad
            for l in sorted(by_layer.keys()):
                ns = by_layer[l]
                row_h = row_heights[l]
                cur_x = outer_pad + (max_w - row_widths[l]) / 2.0
                for nd in ns:
                    nd.x = cur_x
                    nd.y = cur_y + (row_h - nd.h) / 2.0
                    cur_x += nd.w + gap_cross
                cur_y += row_h + gap_main

            svg_w = max_w + outer_pad * 2
            svg_h = cur_y - gap_main + outer_pad

    # Build SVG elements
    marker_id = f"arrow-{re.sub(r'[^a-zA-Z0-9_-]', '', diagram_id)}"
    parts = [
        f'<svg class="flow-svg" viewBox="0 0 {svg_w:.0f} {svg_h:.0f}" '
        f'width="100%" style="max-width:{svg_w:.0f}px;height:auto;display:block" '
        'role="img" aria-label="Architecture Flowchart">',
        "<defs>",
        f'<marker id="{marker_id}" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '<path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="var(--amber)"/>',
        "</marker>",
        "</defs>",
    ]

    # Subgraph boxes
    for title, x, y, w, h in sg_rects:
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            'fill="var(--bg)" stroke="var(--line)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x + 12:.1f}" y="{y + 20:.1f}" fill="var(--amber)" '
            'font-family="var(--mono)" font-size="10.5" font-weight="600" '
            f'letter-spacing="0.08em">{html.escape(title.upper())}</text>'
        )

    # Edges (smooth cubic curves)
    for u_id, v_id in edges:
        if u_id not in nodes or v_id not in nodes:
            continue
        u, v = nodes[u_id], nodes[v_id]
        if direction == "LR":
            x1, y1 = u.x + u.w, u.y + u.h / 2.0
            x2, y2 = v.x, v.y + v.h / 2.0
            dx = max(20.0, abs(x2 - x1) * 0.45)
            d = f"M {x1:.1f} {y1:.1f} C {x1 + dx:.1f} {y1:.1f}, {x2 - dx:.1f} {y2:.1f}, {x2:.1f} {y2:.1f}"
        else:
            # If same row in TD, connect horizontally
            if abs(u.y - v.y) < 12.0:
                if u.x < v.x:
                    x1, y1 = u.x + u.w, u.y + u.h / 2.0
                    x2, y2 = v.x, v.y + v.h / 2.0
                else:
                    x1, y1 = u.x, u.y + u.h / 2.0
                    x2, y2 = v.x + v.w, v.y + v.h / 2.0
                d = f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}"
            else:
                x1, y1 = u.x + u.w / 2.0, u.y + u.h
                x2, y2 = v.x + v.w / 2.0, v.y
                dy = max(16.0, abs(y2 - y1) * 0.45)
                d = f"M {x1:.1f} {y1:.1f} C {x1:.1f} {y1 + dy:.1f}, {x2:.1f} {y2 - dy:.1f}, {x2:.1f} {y2:.1f}"
        parts.append(
            f'<path d="{d}" fill="none" stroke="var(--amber-dim)" '
            f'stroke-width="1.35" marker-end="url(#{marker_id})"/>'
        )

    # Node boxes + multi-line labels
    for nid in node_order:
        nd = nodes[nid]
        parts.append(
            f'<rect x="{nd.x:.1f}" y="{nd.y:.1f}" width="{nd.w:.1f}" height="{nd.h:.1f}" '
            'fill="var(--panel)" stroke="var(--line)" stroke-width="1"/>'
        )
        # Subtle top amber accent rule on each node
        parts.append(
            f'<line x1="{nd.x:.1f}" y1="{nd.y:.1f}" x2="{nd.x + nd.w:.1f}" y2="{nd.y:.1f}" '
            'stroke="var(--amber)" stroke-width="1.5"/>'
        )
        total_text_h = len(nd.lines) * line_h
        start_y = nd.y + (nd.h - total_text_h) / 2.0 + 11.5
        for idx, text_line in enumerate(nd.lines):
            fill = "var(--ink)" if idx == 0 else "var(--ink-2)"
            weight = "600" if idx == 0 else "400"
            size = "11.5" if idx == 0 else "10.5"
            ty = start_y + idx * line_h
            parts.append(
                f'<text x="{nd.x + nd.w / 2.0:.1f}" y="{ty:.1f}" text-anchor="middle" '
                f'fill="{fill}" font-family="var(--mono)" font-size="{size}" '
                f'font-weight="{weight}">{html.escape(text_line)}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)
