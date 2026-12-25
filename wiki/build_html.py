#!/usr/bin/env python3
"""Build a multi-page Qoder/DeepWiki + QuantLib-style Repo Wiki under wiki/.

Outputs:
- wiki/index.html                      Overview landing page
- wiki/<chapter>.html                  7 separate chapter pages (sorted A-Z)
- wiki/az-index.html                   Alphabetical A-Z Navigator (chapters, namespaces, classes, functions)
- wiki/api/index.html                  QuantLib-style API Reference Directory & Class Hierarchy
- wiki/api/<namespace>.html            one API Reference page per namespace (AST-extracted from git-tracked .py)
- wiki/assets/{wiki.css,wiki.js,search-index.js}

Guarantees:
- Only git-tracked files (`git ls-files`) are indexed or linked.
- Never dumps all chapters or all APIs onto a single page.
- Offline & zero-dependency: opens directly via file:// in any browser.
- Fails when a chapter names something the code does not define (`stale_names`), so the text cannot fall behind.
"""

from __future__ import annotations

import ast
import html
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

WIKI_DIR = Path(__file__).resolve().parent
REPO_ROOT = WIKI_DIR.parent
if str(WIKI_DIR) not in sys.path:
    sys.path.insert(0, str(WIKI_DIR))

from api_extractor import ClassSpec, FuncSpec, ModuleSpec, extract_api, namespace_for_path  # noqa: E402
from svg_flowchart import render_mermaid_svg  # noqa: E402

HOME_PAGE = ("HOME", "Home.md", "index.html", "Overview")

CHAPTERS = [
    ("ARCH", "Architecture-and-Conventions.md", "architecture-and-conventions.html", "Architecture & Conventions"),
    ("ASST", "Asset-Classes-and-Products.md", "asset-classes-and-products.html", "Asset Classes & Products"),
    ("MKT", "Market-Data-and-Pricing-Environment.md", "market-data-and-pricing-environment.html", "Market Data & Pricing Environment"),
    ("VAL", "Model-Validation-Testing-and-Examples.md", "model-validation-testing-and-examples.html", "Model Validation, Testing & Examples"),
    ("PORT", "Portfolio-Backtest-and-Simulation.md", "portfolio-backtest-and-simulation.html", "Portfolio, Backtest & Simulation"),
    ("ENG", "Pricing-Engines-and-Execution.md", "pricing-engines-and-execution.html", "Pricing Engines & Execution"),
    ("RISK", "Risk-and-Regulatory-Capital.md", "risk-and-regulatory-capital.html", "Risk & Regulatory Capital"),
]

assert [c[3] for c in CHAPTERS] == sorted(c[3] for c in CHAPTERS), "CHAPTERS must be sorted A-Z"

ALL_MD_PAGES = [HOME_PAGE] + CHAPTERS
MD_TO_HTML = {md: out for _, md, out, _ in ALL_MD_PAGES}

VERSION = re.search(
    r'^version\s*=\s*"([^"]+)"', (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M
).group(1)

# words chapters put in backticks that no Python file defines
NOT_CODE = {"True", "False", "None", "accel"}


def stale_names(tracked_files: set[str]) -> dict[str, list[str]]:
    """Chapter -> the names it puts in `backticks` that no tracked quantark module defines and no tracked path has."""
    defined: set[str] = set(NOT_CODE)
    for rel in tracked_files:
        defined.update(rel.replace(".", "/").split("/"))
        if not (rel.startswith("quantark/") and rel.endswith(".py") and (REPO_ROOT / rel).exists()):
            continue
        for node in ast.walk(ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                defined.add(node.name)
            elif isinstance(node, ast.arg):
                defined.add(node.arg)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                defined.add(node.id)
    stale: dict[str, list[str]] = {}
    for _, md, _, _ in ALL_MD_PAGES:
        prose = re.sub(r"```.*?```", "", (WIKI_DIR / md).read_text(encoding="utf-8"), flags=re.S)
        names = {
            word
            for code in re.findall(r"`([^`\n]+)`", prose)
            for word in re.findall(r"(?<![\w-])[A-Za-z_]\w{3,}", re.sub(r'"[^"]*"', "", code))
        }
        if missing := sorted(names - defined - {"install"}):
            stale[md] = missing
    return stale


def get_git_tracked() -> tuple[set[str], set[str]]:
    out = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True)
    files = {line.strip() for line in out.splitlines() if line.strip()}
    dirs: set[str] = set()
    for f in files:
        d = os.path.dirname(f)
        while d:
            dirs.add(d)
            d = os.path.dirname(d)
    return files, dirs


def slugify(text: str) -> str:
    plain = re.sub(r"`([^`]+)`", r"\1", text)
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
    slug = re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")
    return slug or "section"


def first_doc_line(doc: str, max_len: int = 120) -> str:
    if not doc:
        return ""
    for line in doc.splitlines():
        s = line.strip()
        if s:
            return s if len(s) <= max_len else s[: max_len - 1] + "…"
    return ""


def split_table_row(line: str) -> list[str]:
    """Split a markdown table row on `|` outside backticks."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells: list[str] = []
    cur: list[str] = []
    in_code = False
    for ch in s:
        if ch == "`":
            in_code = not in_code
            cur.append(ch)
        elif ch == "|" and not in_code:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    cells.append("".join(cur).strip())
    return cells


def render_math(expr: str) -> str:
    """Convert inline LaTeX math into clean typographic HTML (no raw backslashes)."""
    s = html.escape(expr.strip())
    # \text{...} -> plain text
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    # \sqrt{...} -> √(...)
    s = re.sub(r"\\sqrt\{([^}]*)\}", r"√(\1)", s)
    # Functions & operators
    replacements = [
        (r"\min", "min"),
        (r"\max", "max"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\gamma", "γ"),
        (r"\rho", "ρ"),
        (r"\sigma", "σ"),
        (r"\Sigma", "Σ"),
        (r"\psi", "ψ"),
        (r"\Phi", "Φ"),
        (r"\top", "ᵀ"),
        (r"\cdot", "·"),
        (r"\times", "×"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"\neq", "≠"),
        (r"\approx", "≈"),
        (r"\in", "∈"),
    ]
    for latex_tok, uni in replacements:
        s = s.replace(latex_tok, uni)
    # Superscripts & subscripts: ^{...}, _{...}, ^x, _x
    s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9ᵀ\-])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    return f'<span class="math">{s}</span>'


def render_inline(text: str, tracked_files: set[str], tracked_dirs: set[str], source_md: str) -> str:
    placeholders: list[str] = []

    def stash(fragment: str) -> str:
        idx = len(placeholders)
        placeholders.append(fragment)
        return f"\x00PH{idx}\x00"

    def repl_code(m: re.Match[str]) -> str:
        return stash(f"<code>{html.escape(m.group(1))}</code>")

    text = re.sub(r"`([^`]+)`", repl_code, text)

    def repl_math(m: re.Match[str]) -> str:
        return stash(render_math(m.group(1)))

    text = re.sub(r"\$([^$]+)\$", repl_math, text)

    def repl_link(m: re.Match[str]) -> str:
        label_raw, target = m.group(1), m.group(2)
        label = render_inline(label_raw, tracked_files, tracked_dirs, source_md)
        base, _, frag = target.partition("#")
        if base in MD_TO_HTML:
            href = MD_TO_HTML[base] + (f"#{frag}" if frag else "")
            return stash(f'<a href="{href}" class="wiki-link">{label}</a>')
        if target.startswith("../"):
            rel = base[3:].rstrip("/")
            if rel not in tracked_files and rel not in tracked_dirs:
                raise ValueError(
                    f"Non-git-tracked link '{target}' found in wiki/{source_md}. "
                    "Remove or replace with a git-tracked path."
                )
        return stash(f'<a href="{html.escape(target, quote=True)}" class="repo-link">{label}</a>')

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)
    text = html.escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)

    for idx, fragment in enumerate(placeholders):
        text = text.replace(f"\x00PH{idx}\x00", fragment)
    return text


def render_markdown(
    md_text: str,
    tracked_files: set[str],
    tracked_dirs: set[str],
    source_md: str,
) -> tuple[str, list[tuple[int, str, str]]]:
    lines = md_text.splitlines()
    out: list[str] = []
    toc: list[tuple[int, str, str]] = []
    seen_slugs: dict[str, int] = defaultdict(int)
    i = 0
    n = len(lines)

    while i < n and not lines[i].strip():
        i += 1
    if i < n and lines[i].startswith("# "):
        i += 1

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            out.append('<hr class="rule">')
            i += 1
            continue

        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            raw_code = "\n".join(code_lines)
            if lang == "mermaid":
                diag_id = f"{slugify(source_md)}-{len(out)}"
                svg_markup = render_mermaid_svg(raw_code, diagram_id=diag_id)
                out.append(
                    '<div class="diagram-box">'
                    '<div class="diagram-head"><span>ARCHITECTURE DIAGRAM // SVG</span>'
                    '<button class="copy-btn" type="button" data-copy>COPY MERMAID</button></div>'
                    f'<div class="diagram-canvas">{svg_markup}</div>'
                    '<details class="diagram-src"><summary>View Mermaid source</summary>'
                    f'<pre><code>{html.escape(raw_code)}</code></pre></details>'
                    "</div>"
                )
            else:
                lang_label = lang.upper() if lang else "TEXT"
                out.append(
                    '<div class="code-box">'
                    f'<div class="code-head"><span>{html.escape(lang_label)}</span>'
                    '<button class="copy-btn" type="button" data-copy>COPY</button></div>'
                    f'<pre><code>{html.escape(raw_code)}</code></pre>'
                    "</div>"
                )
            continue

        hm = re.match(r"^(#{2,4})\s+(.*)$", stripped)
        if hm:
            level = len(hm.group(1))
            raw_title = hm.group(2)
            plain_title = re.sub(r"`([^`]+)`", r"\1", raw_title)
            plain_title = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain_title)
            base_slug = slugify(plain_title)
            seen_slugs[base_slug] += 1
            slug = base_slug if seen_slugs[base_slug] == 1 else f"{base_slug}-{seen_slugs[base_slug]}"
            if level <= 3:
                toc.append((level, slug, plain_title))
            out.append(
                f'<h{level} id="{slug}">'
                f'{render_inline(raw_title, tracked_files, tracked_dirs, source_md)}'
                f'<a class="anchor-link" href="#{slug}" aria-label="Link to section">#</a>'
                f"</h{level}>"
            )
            i += 1
            continue

        if "|" in line and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", lines[i + 1]):
            header_cells = split_table_row(line)
            i += 2
            rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(split_table_row(lines[i]))
                i += 1
            thead = "".join(
                f"<th>{render_inline(c, tracked_files, tracked_dirs, source_md)}</th>"
                for c in header_cells
            )
            tbody_rows = [
                "<tr>"
                + "".join(
                    f"<td>{render_inline(c, tracked_files, tracked_dirs, source_md)}</td>"
                    for c in row
                )
                + "</tr>"
                for row in rows
            ]
            out.append(
                '<div class="table-wrap"><table>'
                f"<thead><tr>{thead}</tr></thead>"
                f'<tbody>{"".join(tbody_rows)}</tbody>'
                "</table></div>"
            )
            continue

        if re.match(r"^\s*([-*]|\d+\.)\s+", line):
            is_ordered = bool(re.match(r"^\s*\d+\.\s+", line))
            list_tag = "ol" if is_ordered else "ul"
            items: list[str] = []
            while i < n:
                cur_line = lines[i]
                cur_stripped = cur_line.strip()
                if re.match(r"^\s*([-*]|\d+\.)\s+", cur_line):
                    indent = len(cur_line) - len(cur_line.lstrip(" "))
                    item_text = re.sub(r"^\s*([-*]|\d+\.)\s+", "", cur_line)
                    rendered = render_inline(item_text, tracked_files, tracked_dirs, source_md)
                    if indent >= 2 and items:
                        items[-1] = items[-1] + f'<div class="sub-item">{rendered}</div>'
                    else:
                        items.append(rendered)
                    i += 1
                elif cur_stripped.startswith("```") and cur_line.startswith(" ") and items:
                    # Indented fenced code block belonging to the current list item
                    lang = cur_stripped[3:].strip().lower()
                    code_lines = []
                    i += 1
                    while i < n and not lines[i].strip().startswith("```"):
                        code_lines.append(lines[i].lstrip() if lines[i].startswith("   ") else lines[i])
                        i += 1
                    i += 1  # consume closing fence
                    lang_label = lang.upper() if lang else "TEXT"
                    items[-1] += (
                        '<div class="code-box">'
                        f'<div class="code-head"><span>{html.escape(lang_label)}</span>'
                        '<button class="copy-btn" type="button" data-copy>COPY</button></div>'
                        f'<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>'
                        "</div>"
                    )
                else:
                    break
            out.append(f"<{list_tag}>{''.join(f'<li>{it}</li>' for it in items)}</{list_tag}>")
            continue

        para_lines = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "```", "---"))
            and not re.match(r"^\s*([-*]|\d+\.)\s+", lines[i])
            and not ("|" in lines[i] and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", lines[i + 1]))
        ):
            para_lines.append(lines[i].strip())
            i += 1
        out.append(f"<p>{render_inline(' '.join(para_lines), tracked_files, tracked_dirs, source_md)}</p>")

    return "\n".join(out), toc


SHARED_CSS = """\
:root {
  --bg: #000000;
  --panel: #0b0b0b;
  --row: #111111;
  --line: #262626;
  --hair: #1a1a1a;
  --ink: #e8e6df;
  --ink-2: #a3a199;
  --ink-3: #6f6d66;
  --amber: #ffa028;
  --amber-dim: #9e6318;
  --up: #3ecf6e;
  --dn: #ff5a4f;
  --bar-bg: #000000;
  --bar-panel: #0d0d0d;
  --bar-line: #262626;
  --bar-ink: #e8e6df;
  --bar-muted: #8a8880;
  --bar-amber: #ffa028;
  --sans: "Helvetica Neue", Helvetica, Inter, Arial, sans-serif;
  --mono: "SF Mono", "JetBrains Mono", "IBM Plex Mono", Menlo, Consolas, monospace;
  --chrome-h: 82px;
}

@media (prefers-color-scheme: light) {
  :root:not([data-theme="dark"]) {
    --bg: #f4f2ec;
    --panel: #ebe8e0;
    --row: #e6e2d8;
    --line: #cbc7bb;
    --hair: #dedad0;
    --ink: #111110;
    --ink-2: #46443e;
    --ink-3: #77746b;
    --amber: #b35a00;
    --amber-dim: #8a4700;
    --up: #13803a;
    --dn: #c42b20;
  }
}

:root[data-theme="light"] {
  --bg: #f4f2ec;
  --panel: #ebe8e0;
  --row: #e6e2d8;
  --line: #cbc7bb;
  --hair: #dedad0;
  --ink: #111110;
  --ink-2: #46443e;
  --ink-3: #77746b;
  --amber: #b35a00;
  --amber-dim: #8a4700;
  --up: #13803a;
  --dn: #c42b20;
}

* { box-sizing: border-box; }

html {
  scroll-behavior: smooth;
  scroll-padding-top: calc(var(--chrome-h) + 18px);
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 15px;
  line-height: 1.56;
}

body { margin: 0; background: var(--bg); color: var(--ink); }

/* Top frozen terminal chrome (dark in both themes) */
.chrome {
  position: sticky;
  top: 0;
  z-index: 120;
  background: var(--bar-bg);
  color: var(--bar-ink);
  border-bottom: 1px solid var(--bar-line);
}

.func-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding: 9px 20px;
  border-bottom: 1px solid var(--bar-line);
  font-family: var(--mono);
  font-size: 12px;
}

.brand-group { display: flex; align-items: center; gap: 12px; min-width: 0; }

.menu-btn {
  display: none;
  background: var(--bar-panel);
  color: var(--bar-amber);
  border: 1px solid var(--bar-line);
  padding: 3px 8px;
  font-family: var(--mono);
  font-size: 11px;
  cursor: pointer;
}

.brand {
  background: var(--bar-amber);
  color: #000;
  font-weight: 700;
  letter-spacing: 0.08em;
  padding: 2px 8px;
  text-decoration: none;
  border: none;
}
.brand:hover { border: none; }

.mnemonic {
  color: var(--bar-amber);
  font-weight: 600;
  letter-spacing: 0.06em;
  white-space: nowrap;
}

.ctx { color: var(--bar-muted); display: flex; gap: 14px; white-space: nowrap; }
.ctx span b { color: var(--bar-ink); font-weight: 500; }

.controls { display: flex; align-items: center; gap: 8px; }

.jump-trigger {
  background: var(--bar-panel);
  color: var(--bar-muted);
  border: 1px solid var(--bar-line);
  padding: 4px 10px;
  font-family: var(--mono);
  font-size: 11.5px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 10px;
  white-space: nowrap;
}
.jump-trigger:hover { border-color: var(--bar-amber); color: var(--bar-ink); }
.jump-trigger kbd {
  font-family: var(--mono);
  font-size: 10px;
  color: var(--bar-amber);
  border: 1px solid var(--bar-line);
  padding: 0 4px;
}

#theme-toggle {
  background: var(--bar-panel);
  color: var(--bar-amber);
  border: 1px solid var(--bar-amber);
  padding: 4px 10px;
  font-family: var(--mono);
  font-size: 11px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  cursor: pointer;
  white-space: nowrap;
}
#theme-toggle:hover { background: var(--bar-amber); color: #000; }

/* Alphabetical A-Z quick bar in frozen chrome */
.az-bar {
  display: flex;
  align-items: center;
  gap: 2px;
  padding: 0 20px;
  background: var(--bar-panel);
  overflow-x: auto;
  scrollbar-width: none;
  font-family: var(--mono);
  font-size: 11px;
}
.az-bar::-webkit-scrollbar { display: none; }

.az-bar-label {
  color: var(--bar-amber);
  font-weight: 600;
  letter-spacing: 0.06em;
  padding-right: 10px;
  margin-right: 6px;
  border-right: 1px solid var(--bar-line);
  white-space: nowrap;
  text-decoration: none;
}

.az-letter {
  display: inline-block;
  padding: 7px 7px;
  color: var(--bar-ink);
  text-decoration: none;
  border-bottom: 2px solid transparent;
  font-variant-numeric: tabular-nums;
}
.az-letter:hover { color: var(--bar-amber); border-bottom-color: var(--bar-amber); }
.az-letter.empty { color: #3d3c38; pointer-events: none; }

/* 3-Pane Shell */
.shell {
  display: grid;
  grid-template-columns: 276px minmax(0, 1fr) 238px;
  max-width: 1520px;
  margin: 0 auto;
  min-height: calc(100vh - var(--chrome-h));
}

.left-rail {
  position: sticky;
  top: var(--chrome-h);
  height: calc(100vh - var(--chrome-h));
  overflow-y: auto;
  border-right: 1px solid var(--line);
  padding: 18px 0 36px;
  background: var(--bg);
}

.rail-group { margin-bottom: 20px; }

.rail-heading {
  padding: 0 18px 8px;
  font-family: var(--mono);
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--ink-3);
}

.side-link {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 18px;
  font-size: 13.5px;
  color: var(--ink-2);
  text-decoration: none;
  border-left: 2px solid transparent;
}
.side-link:hover { color: var(--ink); background: var(--row); border-bottom: none; }
.side-link.active {
  color: var(--amber);
  font-weight: 600;
  border-left-color: var(--amber);
  background: var(--panel);
}

.side-code { font-family: var(--mono); font-size: 10.5px; color: var(--ink-3); flex-shrink: 0; }
.side-link.active .side-code { color: var(--amber); }

.pkg-link {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  padding: 4px 18px;
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--ink-2);
  text-decoration: none;
  border-left: 2px solid transparent;
}
.pkg-link:hover { color: var(--amber); background: var(--row); border-bottom: none; }
.pkg-link.active {
  color: var(--amber);
  font-weight: 600;
  border-left-color: var(--amber);
  background: var(--panel);
}
.pkg-count { color: var(--ink-3); font-size: 10.5px; flex-shrink: 0; }

/* Center reading pane */
.center-pane { min-width: 0; padding: 28px 40px 64px; }

.breadcrumb {
  font-family: var(--mono);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-3);
  margin-bottom: 14px;
}
.breadcrumb a { color: var(--ink-2); }
.breadcrumb a:hover { color: var(--amber); }

.page-header {
  padding-bottom: 20px;
  margin-bottom: 24px;
  border-bottom: 1px solid var(--line);
}

.page-meta {
  font-family: var(--mono);
  font-size: 11px;
  color: var(--amber);
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin-bottom: 6px;
}

.page-header h1 {
  margin: 0;
  font-size: 30px;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.15;
}

.doc-body { max-width: 92ch; }

.doc-body h2 {
  margin: 32px 0 12px;
  padding-top: 16px;
  border-top: 1px solid var(--hair);
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.01em;
}
.doc-body h2:first-child { margin-top: 0; padding-top: 0; border-top: none; }

.doc-body h3 {
  margin: 22px 0 8px;
  font-family: var(--mono);
  font-size: 13px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--amber);
}

.doc-body h4 {
  margin: 16px 0 6px;
  font-size: 14px;
  font-weight: 700;
  color: var(--ink);
}

.anchor-link { margin-left: 8px; font-family: var(--mono); font-size: 13px; color: var(--ink-3); opacity: 0; }
h2:hover .anchor-link, h3:hover .anchor-link { opacity: 1; }

.doc-body p { margin: 0 0 13px; }
.doc-body ul, .doc-body ol { margin: 0 0 14px; padding-left: 20px; }
.doc-body li { margin-bottom: 6px; }

.sub-item {
  margin-top: 4px;
  padding-left: 12px;
  border-left: 1px solid var(--line);
  color: var(--ink-2);
  font-size: 14px;
}

hr.rule { border: 0; border-top: 1px solid var(--hair); margin: 22px 0; }

a { color: var(--amber); text-decoration: none; border-bottom: 1px solid transparent; }
a:hover { border-bottom-color: var(--amber); }

code {
  font-family: var(--mono);
  font-size: 12.5px;
  background: var(--panel);
  padding: 1px 5px;
  border: 1px solid var(--hair);
}

.math { font-family: var(--mono); font-size: 12.5px; color: var(--ink); }
.math sup, .math sub { font-size: 9.5px; line-height: 0; }

.code-box, .diagram-box { margin: 14px 0 18px; border: 1px solid var(--line); background: var(--panel); }

.diagram-canvas {
  padding: 14px;
  overflow-x: auto;
  background: var(--bg);
}

.diagram-src {
  border-top: 1px solid var(--hair);
}

.diagram-src > summary {
  cursor: pointer;
  padding: 6px 12px;
  font-family: var(--mono);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-3);
}

.diagram-src > summary:hover { color: var(--amber); }

.code-head, .diagram-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 5px 12px;
  border-bottom: 1px solid var(--line);
  font-family: var(--mono);
  font-size: 10.5px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--amber);
}

.copy-btn {
  background: transparent;
  color: var(--ink-3);
  border: 1px solid var(--line);
  padding: 1px 7px;
  font-family: var(--mono);
  font-size: 10px;
  cursor: pointer;
}
.copy-btn:hover { color: var(--amber); border-color: var(--amber); }

.code-box pre, .diagram-box pre {
  margin: 0;
  padding: 12px 14px;
  overflow-x: auto;
  font-family: var(--mono);
  font-size: 12.5px;
  line-height: 1.46;
  color: var(--ink);
}
.code-box pre code { background: transparent; border: none; padding: 0; }

.table-wrap { overflow-x: auto; margin: 14px 0 18px; }

table {
  width: 100%;
  border-collapse: collapse;
  font-family: var(--mono);
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}

th {
  text-align: left;
  padding: 8px 10px;
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--amber-dim);
  border-bottom: 1px solid var(--amber-dim);
  white-space: nowrap;
}

td { padding: 7px 10px; border-bottom: 1px solid var(--hair); vertical-align: top; }
tbody tr:hover { background: var(--row); }
td.num, th.num { text-align: right; }

/* KPI Strip */
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  margin: 18px 0 26px;
}
.kpi { padding: 12px 14px; border-right: 1px solid var(--hair); }
.kpi:first-child { padding-left: 0; }
.kpi:last-child { border-right: none; }
.kpi-label {
  font-family: var(--mono);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--ink-3);
}
.kpi-val {
  font-family: var(--mono);
  font-size: 22px;
  font-weight: 600;
  color: var(--amber);
  font-variant-numeric: tabular-nums;
  margin-top: 2px;
}

/* QuantLib-style API Reference Cards */
.api-toolbar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin-bottom: 20px;
}

.api-card {
  content-visibility: auto;             /* long API pages: lay out a card only near the screen */
  contain-intrinsic-size: auto 320px;
  border: 1px solid var(--line);
  background: var(--bg);
  margin-bottom: 20px;
}
.api-card.hidden { display: none; }

.api-card-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  padding: 10px 14px;
  background: var(--panel);
  border-bottom: 1px solid var(--line);
  flex-wrap: wrap;
}

.api-sig {
  font-family: var(--mono);
  font-size: 13.5px;
  font-weight: 600;
  color: var(--ink);
  word-break: break-word;
}
.api-sig .kw { color: var(--ink-3); font-weight: 400; }
.api-sig .sym { color: var(--amber); }
.api-sig .ret { color: var(--ink-2); }

.api-badges {
  display: flex;
  align-items: center;
  gap: 8px;
  font-family: var(--mono);
  font-size: 10.5px;
  flex-shrink: 0;
}

.badge {
  border: 1px solid var(--line);
  padding: 1px 6px;
  color: var(--amber);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.src-link { color: var(--ink-3); font-size: 11px; }
.src-link:hover { color: var(--amber); }

.api-card-body { padding: 12px 14px; }

.api-inherit {
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--ink-2);
  margin-bottom: 10px;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--hair);
}
.api-inherit b { color: var(--ink-3); text-transform: uppercase; font-size: 10.5px; letter-spacing: 0.06em; }

.api-doc {
  margin: 0 0 12px;
  white-space: pre-wrap;
  font-family: var(--sans);
  font-size: 13.5px;
  color: var(--ink-2);
  line-height: 1.5;
}

.api-subhead {
  font-family: var(--mono);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--amber-dim);
  margin: 12px 0 6px;
}

.method-list { border-top: 1px solid var(--hair); }

details.method-item {
  border-bottom: 1px solid var(--hair);
}

details.method-item > summary {
  list-style: none;
  cursor: pointer;
  padding: 7px 4px;
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px;
  font-family: var(--mono);
  font-size: 12px;
}
details.method-item > summary::-webkit-details-marker { display: none; }
details.method-item > summary:hover { background: var(--row); }

.m-sig { color: var(--ink); word-break: break-word; }
.m-sig .m-name { color: var(--amber); font-weight: 600; }
.m-sig .m-dec { color: var(--ink-3); margin-right: 6px; }
.m-sig .m-ret { color: var(--ink-2); }
.m-line { color: var(--ink-3); font-size: 11px; flex-shrink: 0; }

.m-doc {
  margin: 0 0 10px 14px;
  padding: 8px 12px;
  border-left: 2px solid var(--line);
  background: var(--panel);
  white-space: pre-wrap;
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--ink-2);
  line-height: 1.48;
  overflow-x: auto;
}

/* Prev / Next chapter footer */
.pager {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  margin-top: 40px;
  padding-top: 20px;
  border-top: 1px solid var(--line);
}
.pager-link { display: block; padding: 12px 14px; border: 1px solid var(--line); background: var(--panel); text-decoration: none; }
.pager-link:hover { border-color: var(--amber); }
.pager-link.next { text-align: right; }
.pager-dir { font-family: var(--mono); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--ink-3); }
.pager-title { margin-top: 4px; font-size: 14.5px; font-weight: 600; color: var(--ink); }

/* Right "On This Page" TOC */
.right-rail {
  position: sticky;
  top: var(--chrome-h);
  height: calc(100vh - var(--chrome-h));
  overflow-y: auto;
  border-left: 1px solid var(--line);
  padding: 18px 16px 32px;
}

.toc-title {
  font-family: var(--mono);
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--ink-3);
  margin-bottom: 10px;
}

.toc-list { list-style: none; margin: 0; padding: 0; }
.toc-list li { margin-bottom: 4px; }

.toc-link {
  display: block;
  font-size: 12px;
  font-family: var(--mono);
  color: var(--ink-2);
  padding: 2px 0 2px 10px;
  border-left: 2px solid transparent;
  text-decoration: none;
  line-height: 1.35;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.toc-link.lvl-3 { padding-left: 18px; font-size: 11.5px; color: var(--ink-3); }
.toc-link:hover { color: var(--ink); border-bottom: none; }
.toc-link.active { color: var(--amber); border-left-color: var(--amber); }

/* A-Z & Filter Controls */
.az-controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 20px; }

.az-filter-input {
  background: var(--panel);
  color: var(--ink);
  border: 1px solid var(--line);
  padding: 6px 10px;
  font-family: var(--mono);
  font-size: 12.5px;
  min-width: 240px;
  outline: none;
}
.az-filter-input:focus { border-color: var(--amber); }

.az-tab {
  background: var(--panel);
  color: var(--ink-2);
  border: 1px solid var(--line);
  padding: 5px 10px;
  font-family: var(--mono);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  cursor: pointer;
}
.az-tab.active, .az-tab:hover { border-color: var(--amber); color: var(--amber); }

.az-group { margin-bottom: 28px; padding-top: 12px; border-top: 1px solid var(--line); }
.az-group.hidden, .az-entry.hidden { display: none; }

.az-group-head {
  font-family: var(--mono);
  font-size: 28px;
  font-weight: 700;
  color: var(--amber);
  line-height: 1;
  margin: 0 0 12px;
}

.az-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px 20px; }

.az-entry {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px;
  padding: 5px 0;
  border-bottom: 1px solid var(--hair);
  font-size: 13px;
  font-family: var(--mono);
}

.az-kind {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--ink-3);
  border: 1px solid var(--line);
  padding: 1px 5px;
  flex-shrink: 0;
}

/* Quick Jump Modal (Cmd+K / /) */
.modal-backdrop {
  display: none;
  position: fixed;
  inset: 0;
  z-index: 200;
  background: rgba(0, 0, 0, 0.72);
  align-items: flex-start;
  justify-content: center;
  padding-top: 11vh;
}
.modal-backdrop.open { display: flex; }

.modal-box { width: min(680px, calc(100vw - 32px)); background: var(--bg); border: 1px solid var(--amber); }

.modal-input {
  width: 100%;
  background: var(--panel);
  color: var(--ink);
  border: none;
  border-bottom: 1px solid var(--line);
  padding: 12px 16px;
  font-family: var(--mono);
  font-size: 13.5px;
  outline: none;
}

.modal-results { max-height: 58vh; overflow-y: auto; }

.modal-item {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  padding: 8px 16px;
  border-bottom: 1px solid var(--hair);
  color: var(--ink);
  text-decoration: none;
  font-family: var(--mono);
  font-size: 12.5px;
}
.modal-item:hover { background: var(--row); color: var(--amber); border-bottom-color: var(--hair); }
.modal-item-meta { font-size: 10.5px; color: var(--ink-3); flex-shrink: 0; }

@media (max-width: 1120px) {
  .shell { grid-template-columns: 256px minmax(0, 1fr); }
  .right-rail { display: none; }
}

@media (max-width: 820px) {
  .menu-btn { display: inline-block; }
  .ctx { display: none; }
  .func-bar { padding: 9px 14px; }
  .az-bar { padding: 0 14px; }
  .shell { grid-template-columns: minmax(0, 1fr); }
  .left-rail {
    display: none;
    position: fixed;
    top: var(--chrome-h);
    left: 0;
    width: 284px;
    z-index: 150;
    border-right: 1px solid var(--amber);
  }
  .left-rail.open { display: block; }
  .center-pane { padding: 20px 16px 48px; }
  .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .az-grid { grid-template-columns: minmax(0, 1fr); }
  .pager { grid-template-columns: minmax(0, 1fr); }
}
"""

SHARED_JS = """\
(function() {
  var root = document.documentElement;
  var rootPrefix = root.getAttribute('data-root') || '';
  var themeBtn = document.getElementById('theme-toggle');

  function effectiveTheme() {
    var attr = root.getAttribute('data-theme');
    if (attr === 'light' || attr === 'dark') return attr;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  }

  function syncThemeBtn() {
    if (!themeBtn) return;
    themeBtn.textContent = effectiveTheme() === 'dark' ? 'LIGHT' : 'DARK';
  }

  if (themeBtn) {
    themeBtn.addEventListener('click', function() {
      var next = effectiveTheme() === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('quantark-wiki-theme', next); } catch (e) {}
      syncThemeBtn();
    });
    syncThemeBtn();
  }

  var menuBtn = document.getElementById('menu-toggle');
  var leftRail = document.getElementById('left-rail');
  if (menuBtn && leftRail) {
    menuBtn.addEventListener('click', function() { leftRail.classList.toggle('open'); });
  }

  document.querySelectorAll('[data-copy]').forEach(function(btn) {
    btn.addEventListener('click', function() {
      var box = btn.closest('.code-box, .diagram-box');
      var pre = box ? box.querySelector('pre') : null;
      if (!pre || !navigator.clipboard) return;
      navigator.clipboard.writeText(pre.textContent || '').then(function() {
        btn.textContent = 'COPIED';
        setTimeout(function() { btn.textContent = 'COPY'; }, 1200);
      });
    });
  });

  // Right TOC scroll-spy
  var tocLinks = Array.prototype.slice.call(document.querySelectorAll('.toc-link'));
  if (tocLinks.length && 'IntersectionObserver' in window) {
    var headings = tocLinks.map(function(a) {
      var href = a.getAttribute('href') || '';
      return href.startsWith('#') ? document.getElementById(href.slice(1)) : null;
    }).filter(Boolean);

    function setTocActive(id) {
      tocLinks.forEach(function(a) {
        a.classList.toggle('active', a.getAttribute('href') === '#' + id);
      });
    }

    var obs = new IntersectionObserver(function(entries) {
      entries.forEach(function(entry) {
        if (entry.isIntersecting) setTocActive(entry.target.id);
      });
    }, { rootMargin: '-96px 0px -70% 0px', threshold: 0.01 });

    headings.forEach(function(h) { obs.observe(h); });
  }

  // Global Quick Jump modal (Cmd+K / Ctrl+K / /)
  var modal = document.getElementById('jump-modal');
  var openBtn = document.getElementById('jump-open');
  var input = document.getElementById('jump-input');
  var results = document.getElementById('jump-results');
  var indexData = window.WIKI_INDEX || [];

  function renderResults(query) {
    if (!results) return;
    var q = (query || '').trim().toLowerCase();
    // best first: the exact name, names that start with the query, names that hold it, then the namespace
    var tiers = [[], [], [], []];
    for (var i = 0; i < indexData.length; i++) {
      var item = indexData[i], label = item.l.toLowerCase(), at = q ? label.indexOf(q) : 0;
      if (at === 0) tiers[label === q ? 0 : 1].push(item);
      else if (at > 0) tiers[2].push(item);
      else if (item.m.toLowerCase().indexOf(q) !== -1) tiers[3].push(item);
    }
    var matches = [].concat(tiers[0], tiers[1], tiers[2], tiers[3]).slice(0, 50);
    results.innerHTML = matches.map(function(item) {
      return '<a class="modal-item" href="' + rootPrefix + item.h + '">' +
        '<span>' + item.l + '</span>' +
        '<span class="modal-item-meta">' + item.m + '</span>' +
      '</a>';
    }).join('') || '<div class="modal-item"><span class="modal-item-meta">No matches</span></div>';
  }

  function openModal() {
    if (!modal) return;
    modal.classList.add('open');
    if (input) { input.value = ''; input.focus(); }
    renderResults('');
  }
  function closeModal() { if (modal) modal.classList.remove('open'); }

  if (openBtn) openBtn.addEventListener('click', openModal);
  if (modal) {
    modal.addEventListener('click', function(e) { if (e.target === modal) closeModal(); });
  }
  if (input) input.addEventListener('input', function() { renderResults(input.value); });

  document.addEventListener('keydown', function(e) {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      openModal();
    } else if (e.key === '/' && document.activeElement.tagName !== 'INPUT') {
      e.preventDefault();
      openModal();
    } else if (e.key === 'Escape') {
      closeModal();
    }
  });

  // A-Z Index filters
  var azInput = document.getElementById('az-filter');
  var azTabs = Array.prototype.slice.call(document.querySelectorAll('.az-tab[data-kind]'));
  if (azInput || azTabs.length) {
    var activeKind = 'all';
    function applyAzFilter() {
      var q = azInput ? azInput.value.trim().toLowerCase() : '';
      document.querySelectorAll('.az-group').forEach(function(group) {
        var visible = 0;
        group.querySelectorAll('.az-entry').forEach(function(el) {
          var kindOk = activeKind === 'all' || el.getAttribute('data-kind') === activeKind;
          var textOk = !q || el.textContent.toLowerCase().indexOf(q) !== -1;
          var show = kindOk && textOk;
          el.classList.toggle('hidden', !show);
          if (show) visible++;
        });
        group.classList.toggle('hidden', visible === 0);
      });
    }
    if (azInput) azInput.addEventListener('input', applyAzFilter);
    azTabs.forEach(function(tab) {
      tab.addEventListener('click', function() {
        activeKind = tab.getAttribute('data-kind');
        azTabs.forEach(function(t) { t.classList.toggle('active', t === tab); });
        applyAzFilter();
      });
    });
  }

  // API Reference page filters + Expand/Collapse all methods
  var apiInput = document.getElementById('api-filter');
  var apiTabs = Array.prototype.slice.call(document.querySelectorAll('.az-tab[data-api-kind]'));
  if (apiInput || apiTabs.length) {
    var apiKind = 'all';
    function applyApiFilter() {
      var q = apiInput ? apiInput.value.trim().toLowerCase() : '';
      document.querySelectorAll('.api-card').forEach(function(card) {
        var kindOk = apiKind === 'all' || card.getAttribute('data-api-kind') === apiKind;
        var textOk = !q || card.textContent.toLowerCase().indexOf(q) !== -1;
        card.classList.toggle('hidden', !(kindOk && textOk));
      });
    }
    if (apiInput) apiInput.addEventListener('input', applyApiFilter);
    apiTabs.forEach(function(tab) {
      tab.addEventListener('click', function() {
        apiKind = tab.getAttribute('data-api-kind');
        apiTabs.forEach(function(t) { t.classList.toggle('active', t === tab); });
        applyApiFilter();
      });
    });
  }

  var expandBtn = document.getElementById('expand-all');
  var collapseBtn = document.getElementById('collapse-all');
  if (expandBtn) {
    expandBtn.addEventListener('click', function() {
      document.querySelectorAll('details.method-item').forEach(function(d) { d.open = true; });
    });
  }
  if (collapseBtn) {
    collapseBtn.addEventListener('click', function() {
      document.querySelectorAll('details.method-item').forEach(function(d) { d.open = false; });
    });
  }
})();
"""


def render_page_shell(
    *,
    page_title: str,
    page_code: str,
    active_key: str,
    root_prefix: str,
    breadcrumb: str,
    body_html: str,
    toc: list[tuple[int, str, str]],
    ns_list: list[tuple[str, str, int, int]],  # (slug, display_name, n_classes, n_funcs)
    available_letters: set[str],
    pager_html: str,
    built_date: str,
    tracked_count: int,
) -> str:
    az_letters_html = [f'<a class="az-bar-label" href="{root_prefix}az-index.html">A–Z INDEX</a>']
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if ch in available_letters:
            href = f"#letter-{ch}" if active_key == "az-index.html" else f"{root_prefix}az-index.html#letter-{ch}"
            az_letters_html.append(f'<a class="az-letter" href="{href}">{ch}</a>')
        else:
            az_letters_html.append(f'<span class="az-letter empty">{ch}</span>')

    chapter_links = []
    for code, _, out_html, title in CHAPTERS:
        cls = "side-link active" if active_key == out_html else "side-link"
        chapter_links.append(
            f'<a class="{cls}" href="{root_prefix}{out_html}"><span>{html.escape(title)}</span>'
            f'<span class="side-code">{code}</span></a>'
        )

    ns_links = []
    for slug, display_name, n_cls, n_fn in ns_list:
        key = f"api/{slug}.html"
        cls = "pkg-link active" if active_key == key else "pkg-link"
        short = display_name.replace("quantark.", "").replace("asset.equity.engine.", "· engine.")
        ns_links.append(
            f'<a class="{cls}" href="{root_prefix}{key}">'
            f'<span>{html.escape(short)}</span>'
            f'<span class="pkg-count">{n_cls}c/{n_fn}f</span></a>'
        )

    toc_items = [
        f'<li><a class="toc-link lvl-{lvl}" href="#{slug}">{html.escape(title)}</a></li>'
        for lvl, slug, title in toc
    ]
    toc_html = "".join(toc_items) or '<li><span class="toc-link">Top of page</span></li>'

    home_cls = "side-link active" if active_key == "index.html" else "side-link"
    api_cls = "side-link active" if active_key == "api/index.html" else "side-link"
    az_cls = "side-link active" if active_key == "az-index.html" else "side-link"

    return f"""<!DOCTYPE html>
<html lang="en" data-root="{root_prefix}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(page_title)} — QuantArk Wiki</title>
<script>
(function() {{
  try {{
    var saved = localStorage.getItem('quantark-wiki-theme');
    if (saved === 'light' || saved === 'dark') {{
      document.documentElement.setAttribute('data-theme', saved);
    }}
  }} catch (e) {{}}
}})();
</script>
<link rel="stylesheet" href="{root_prefix}assets/wiki.css">
</head>
<body>
<header class="chrome">
  <div class="func-bar">
    <div class="brand-group">
      <button id="menu-toggle" class="menu-btn" type="button">MENU</button>
      <a class="brand" href="{root_prefix}index.html">QUANTARK</a>
      <span class="mnemonic">{html.escape(page_code)} &lt;GO&gt;</span>
      <div class="ctx">
        <span>VER <b>{VERSION}</b></span>
        <span>GIT FILES <b>{tracked_count:,}</b></span>
        <span>BUILT <b>{built_date}</b></span>
      </div>
    </div>
    <div class="controls">
      <button id="jump-open" class="jump-trigger" type="button"><span>Jump A–Z / API…</span><kbd>/</kbd></button>
      <button id="theme-toggle" type="button">LIGHT</button>
    </div>
  </div>
  <nav class="az-bar" aria-label="Alphabetical Navigator">
    {"".join(az_letters_html)}
  </nav>
</header>

<div class="shell">
  <aside id="left-rail" class="left-rail" aria-label="Wiki Navigation">
    <div class="rail-group">
      <div class="rail-heading">Start</div>
      <a class="{home_cls}" href="{root_prefix}index.html"><span>Overview</span><span class="side-code">HOME</span></a>
      <a class="{api_cls}" href="{root_prefix}api/index.html"><span>API Reference</span><span class="side-code">API</span></a>
      <a class="{az_cls}" href="{root_prefix}az-index.html"><span>A–Z Navigator</span><span class="side-code">A–Z</span></a>
    </div>
    <div class="rail-group">
      <div class="rail-heading">Chapters (A–Z)</div>
      {"".join(chapter_links)}
    </div>
    <div class="rail-group">
      <div class="rail-heading">API Namespaces (A–Z · Git)</div>
      <div class="pkg-list">
        {"".join(ns_links)}
      </div>
    </div>
  </aside>

  <main class="center-pane">
    <div class="breadcrumb">{breadcrumb}</div>
    <div class="page-header">
      <div class="page-meta">QUANTARK WIKI // {html.escape(page_code)}</div>
      <h1>{html.escape(page_title)}</h1>
    </div>
    <article class="doc-body">
      {body_html}
    </article>
    {pager_html}
  </main>

  <aside class="right-rail" aria-label="On This Page">
    <div class="toc-title">On This Page</div>
    <ul class="toc-list">
      {toc_html}
    </ul>
  </aside>
</div>

<div id="jump-modal" class="modal-backdrop" role="dialog" aria-modal="true" aria-label="Quick Jump">
  <div class="modal-box">
    <input id="jump-input" class="modal-input" type="search" placeholder="Search classes, functions, namespaces, chapters…">
    <div id="jump-results" class="modal-results"></div>
  </div>
</div>

<script src="{root_prefix}assets/search-index.js"></script>
<script src="{root_prefix}assets/wiki.js"></script>
</body>
</html>
"""


def render_class_card(
    cls: ClassSpec,
    class_lookup: dict[str, str],
) -> str:
    kind_tag = "enum" if cls.is_enum else ("dataclass" if cls.is_dataclass else "class")
    badge_text = "ENUM" if cls.is_enum else ("DATACLASS" if cls.is_dataclass else "CLASS")

    bases_html = ""
    if cls.bases:
        linked_bases = []
        for b in cls.bases:
            simple = b.split(".")[-1].split("[")[0]
            if simple in class_lookup:
                linked_bases.append(f'<a href="{class_lookup[simple]}">{html.escape(b)}</a>')
            else:
                linked_bases.append(html.escape(b))
        bases_html = f'({", ".join(linked_bases)})'

    inherit_parts = []
    if cls.bases:
        inherit_parts.append(f"<b>Inherits:</b> {bases_html.strip('()')}")
    if cls.subclasses:
        sub_links = [
            f'<a href="{href}">{html.escape(name)}</a>'
            for name, href in cls.subclasses[:18]
        ]
        if len(cls.subclasses) > 18:
            sub_links.append(f"<span>+{len(cls.subclasses) - 18} more</span>")
        inherit_parts.append(f"<b>Inherited by:</b> {', '.join(sub_links)}")

    inherit_block = (
        f'<div class="api-inherit">{" &nbsp;|&nbsp; ".join(inherit_parts)}</div>'
        if inherit_parts
        else ""
    )

    doc_html = (
        f'<div class="api-doc">{html.escape(cls.docstring)}</div>' if cls.docstring else ""
    )

    fields_html = ""
    if cls.fields:
        sub_label = "Enum Members" if cls.is_enum else "Fields / Attributes"
        rows = []
        for f in cls.fields:
            rows.append(
                f"<tr><td><code>{html.escape(f.name)}</code></td>"
                f"<td>{html.escape(f.annotation) if f.annotation else '—'}</td>"
                f"<td>{html.escape(f.default) if f.default else '—'}</td></tr>"
            )
        fields_html = (
            f'<div class="api-subhead">{sub_label}</div>'
            '<div class="table-wrap"><table>'
            "<thead><tr><th>Name</th><th>Type</th><th>Default / Value</th></tr></thead>"
            f'<tbody>{"".join(rows)}</tbody></table></div>'
        )

    methods_html = ""
    if cls.methods:
        m_items = []
        for m in cls.methods:
            dec_html = ""
            if m.decorators:
                dec_str = " ".join(f"@{d}" for d in m.decorators[:2])
                dec_html = f'<span class="m-dec">{html.escape(dec_str)}</span>'
            ret_html = f' <span class="m-ret">-&gt; {html.escape(m.returns)}</span>' if m.returns else ""
            prefix = "async def " if m.is_async else "def "
            m_doc = (
                f'<div class="m-doc">{html.escape(m.docstring)}</div>'
                if m.docstring
                else '<div class="m-doc">(no docstring)</div>'
            )
            m_items.append(
                '<details class="method-item">'
                "<summary>"
                f'<span class="m-sig">{dec_html}{prefix}<span class="m-name">{html.escape(m.name)}</span>'
                f'{html.escape(m.signature)}{ret_html}</span>'
                f'<span class="m-line">L{m.lineno}</span>'
                "</summary>"
                f"{m_doc}"
                "</details>"
            )
        methods_html = (
            f'<div class="api-subhead">Public Member Functions ({len(cls.methods)})</div>'
            f'<div class="method-list">{"".join(m_items)}</div>'
        )

    src_href = f"../../{cls.rel_path}"
    return (
        f'<section id="{cls.anchor}" class="api-card" data-api-kind="{kind_tag}">'
        '<div class="api-card-head">'
        f'<div class="api-sig"><span class="kw">class </span>'
        f'<span class="sym">{html.escape(cls.name)}</span>{bases_html}</div>'
        '<div class="api-badges">'
        f'<span class="badge">{badge_text}</span>'
        f'<a class="src-link" href="{html.escape(src_href, quote=True)}">'
        f'{html.escape(cls.rel_path)}:L{cls.lineno}</a>'
        "</div>"
        "</div>"
        '<div class="api-card-body">'
        f"{inherit_block}{doc_html}{fields_html}{methods_html}"
        "</div>"
        "</section>"
    )


def render_func_card(fn: FuncSpec, module: str, rel_path: str, anchor: str) -> str:
    ret_html = f' <span class="ret">-&gt; {html.escape(fn.returns)}</span>' if fn.returns else ""
    prefix = "async def " if fn.is_async else "def "
    doc_html = f'<div class="api-doc">{html.escape(fn.docstring)}</div>' if fn.docstring else ""
    src_href = f"../../{rel_path}"
    return (
        f'<section id="{anchor}" class="api-card" data-api-kind="function">'
        '<div class="api-card-head">'
        f'<div class="api-sig"><span class="kw">{prefix}</span>'
        f'<span class="sym">{html.escape(fn.name)}</span>'
        f'{html.escape(fn.signature)}{ret_html}</div>'
        '<div class="api-badges">'
        '<span class="badge">FUNCTION</span>'
        f'<a class="src-link" href="{html.escape(src_href, quote=True)}">'
        f'{html.escape(rel_path)}:L{fn.lineno}</a>'
        "</div>"
        "</div>"
        f'<div class="api-card-body">{doc_html}'
        f'<div class="api-inherit"><b>Module:</b> <code>{html.escape(module)}</code></div>'
        "</div>"
        "</section>"
    )


def main() -> None:
    tracked_files, tracked_dirs = get_git_tracked()
    built_date = date.today().isoformat()

    if stale := stale_names(tracked_files):
        raise SystemExit("Names in the chapters that the code does not define:\n" + "\n".join(
            f"  {md}: {', '.join(names)}" for md, names in stale.items()))

    # Extract full AST API surface from git-tracked quantark/**/*.py
    api_by_ns = extract_api(REPO_ROOT, tracked_files)

    # Build sorted namespace list + global simple-name lookup for base-class cross-links
    ns_display: dict[str, str] = {}
    for slug, mods in api_by_ns.items():
        _, disp = namespace_for_path(mods[0].rel_path)
        ns_display[slug] = disp

    ns_list: list[tuple[str, str, int, int]] = []
    class_lookup: dict[str, str] = {}  # ClassName -> "<slug>.html#<anchor>" (relative to wiki/api/)
    total_classes = 0
    total_methods = 0
    total_funcs = 0
    total_mods = 0

    for slug in sorted(api_by_ns.keys()):
        mods = api_by_ns[slug]
        n_cls = sum(len(m.classes) for m in mods)
        n_fn = sum(len(m.functions) for m in mods)
        n_meth = sum(len(c.methods) for m in mods for c in m.classes)
        total_mods += len(mods)
        total_classes += n_cls
        total_methods += n_meth
        total_funcs += n_fn
        ns_list.append((slug, ns_display[slug], n_cls, n_fn))
        for m in mods:
            for c in m.classes:
                class_lookup.setdefault(c.name, f"{slug}.html#{c.anchor}")

    assets_dir = WIKI_DIR / "assets"
    api_dir = WIKI_DIR / "api"
    assets_dir.mkdir(exist_ok=True)
    api_dir.mkdir(exist_ok=True)
    (assets_dir / "wiki.css").write_text(SHARED_CSS, encoding="utf-8")
    (assets_dir / "wiki.js").write_text(SHARED_JS, encoding="utf-8")

    # Pass 1: render markdown chapters & collect A-Z entries
    rendered_pages: list[dict] = []
    az_entries: list[dict] = []

    for code, md_file, out_html, title in ALL_MD_PAGES:
        md_text = (WIKI_DIR / md_file).read_text(encoding="utf-8")
        body_html, toc = render_markdown(md_text, tracked_files, tracked_dirs, md_file)
        rendered_pages.append(
            {
                "code": code,
                "md_file": md_file,
                "out_html": out_html,
                "title": title,
                "body_html": body_html,
                "toc": toc,
            }
        )
        if out_html != "index.html":
            az_entries.append(
                {
                    "label": title,
                    "href": out_html,
                    "kind": "chapter",
                    "meta": f"CHAPTER · {code}",
                }
            )
            for lvl, slug, h_title in toc:
                if lvl == 2:
                    clean_label = re.sub(r"^\d+\.\s+", "", h_title)
                    az_entries.append(
                        {
                            "label": clean_label,
                            "href": f"{out_html}#{slug}",
                            "kind": "topic",
                            "meta": f"TOPIC · {code}",
                        }
                    )

    # Add every API namespace, class, and function to A-Z index
    for slug, disp, n_cls, n_fn in ns_list:
        short = disp.replace("quantark.", "")
        az_entries.append(
            {
                "label": disp,
                "href": f"api/{slug}.html",
                "kind": "namespace",
                "meta": f"API · {n_cls}c/{n_fn}f",
                "sort_key": short.lower(),
            }
        )
        for m in api_by_ns[slug]:
            for c in m.classes:
                az_entries.append(
                    {
                        "label": c.name,
                        "href": f"api/{slug}.html#{c.anchor}",
                        "kind": "class",
                        "meta": f"{'ENUM' if c.is_enum else 'CLASS'} · {short}",
                    }
                )
            for fn in m.functions:
                fn_anchor = "sym-" + re.sub(r"[^a-z0-9]+", "-", f"{m.module}-{fn.name}".lower()).strip("-")
                az_entries.append(
                    {
                        "label": fn.name,
                        "href": f"api/{slug}.html#{fn_anchor}",
                        "kind": "function",
                        "meta": f"FUNC · {short}",
                    }
                )

    dedup: dict[tuple[str, str, str], dict] = {}
    for e in az_entries:
        key = (e["label"].lower(), e["kind"], e["href"])
        if key not in dedup:
            dedup[key] = e

    def entry_sort_key(e: dict) -> str:
        return e.get("sort_key") or e["label"].lstrip("0123456789. ").lower()

    sorted_az = sorted(dedup.values(), key=entry_sort_key)

    grouped_az: dict[str, list[dict]] = defaultdict(list)
    for e in sorted_az:
        first = entry_sort_key(e)[0].upper()
        letter = first if "A" <= first <= "Z" else "#"
        grouped_az[letter].append(e)

    available_letters = {k for k in grouped_az if "A" <= k <= "Z"}

    # Compact search-index.js for instant Cmd+K / '/' jump modal
    search_payload = [{"l": e["label"], "h": e["href"], "m": e["meta"]} for e in sorted_az]
    (assets_dir / "search-index.js").write_text(
        "window.WIKI_INDEX = " + json.dumps(search_payload, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )

    # Pass 2: write Overview + 7 individual chapter HTML pages
    for idx, page in enumerate(rendered_pages):
        prev_page = rendered_pages[idx - 1] if idx > 0 else None
        next_page = rendered_pages[idx + 1] if idx + 1 < len(rendered_pages) else None

        pager_parts = []
        if prev_page:
            pager_parts.append(
                f'<a class="pager-link prev" href="{prev_page["out_html"]}">'
                '<div class="pager-dir">← Previous</div>'
                f'<div class="pager-title">{html.escape(prev_page["title"])}</div></a>'
            )
        else:
            pager_parts.append("<div></div>")
        if next_page:
            pager_parts.append(
                f'<a class="pager-link next" href="{next_page["out_html"]}">'
                '<div class="pager-dir">Next →</div>'
                f'<div class="pager-title">{html.escape(next_page["title"])}</div></a>'
            )
        else:
            pager_parts.append(
                '<a class="pager-link next" href="api/index.html">'
                '<div class="pager-dir">API Reference →</div>'
                f'<div class="pager-title">API Reference ({len(ns_list)} namespaces)</div></a>'
            )
        pager_html = f'<nav class="pager" aria-label="Chapter Navigation">{"".join(pager_parts)}</nav>'

        body = page["body_html"]
        if page["out_html"] == "index.html":
            kpi_strip = (
                '<div class="kpi-strip">'
                f'<div class="kpi"><div class="kpi-label">API Namespaces</div><div class="kpi-val">{len(ns_list)}</div></div>'
                f'<div class="kpi"><div class="kpi-label">Public Classes</div><div class="kpi-val">{total_classes:,}</div></div>'
                f'<div class="kpi"><div class="kpi-label">Public Methods</div><div class="kpi-val">{total_methods:,}</div></div>'
                f'<div class="kpi"><div class="kpi-label">Functions</div><div class="kpi-val">{total_funcs:,}</div></div>'
                "</div>"
            )
            body = kpi_strip + body
            breadcrumb = "Wiki / Overview"
        else:
            breadcrumb = f'<a href="index.html">Wiki</a> / {html.escape(page["title"])}'

        html_doc = render_page_shell(
            page_title=page["title"],
            page_code=page["code"],
            active_key=page["out_html"],
            root_prefix="",
            breadcrumb=breadcrumb,
            body_html=body,
            toc=page["toc"],
            ns_list=ns_list,
            available_letters=available_letters,
            pager_html=pager_html,
            built_date=built_date,
            tracked_count=len(tracked_files),
        )
        (WIKI_DIR / page["out_html"]).write_text(html_doc, encoding="utf-8")

    # Pass 3: write QuantLib-style API Reference Directory (wiki/api/index.html)
    ns_rows = []
    for slug, disp, n_cls, n_fn in ns_list:
        n_mod = len(api_by_ns[slug])
        n_meth = sum(len(c.methods) for m in api_by_ns[slug] for c in m.classes)
        ns_rows.append(
            f'<tr><td><a href="{slug}.html"><code>{html.escape(disp)}</code></a></td>'
            f'<td class="num">{n_mod}</td>'
            f'<td class="num">{n_cls}</td>'
            f'<td class="num">{n_meth}</td>'
            f'<td class="num">{n_fn}</td></tr>'
        )

    # Top base classes with subclasses (Class Hierarchy view)
    all_cls = [c for mods in api_by_ns.values() for m in mods for c in m.classes]
    hierarchy_roots = sorted(
        [c for c in all_cls if len(c.subclasses) >= 2],
        key=lambda c: (-len(c.subclasses), c.name.lower()),
    )[:40]
    hier_rows = []
    for c in hierarchy_roots:
        sub_links = ", ".join(
            f'<a href="{href}">{html.escape(name)}</a>' for name, href in c.subclasses[:10]
        )
        if len(c.subclasses) > 10:
            sub_links += f" (+{len(c.subclasses) - 10} more)"
        hier_rows.append(
            f'<tr><td><a href="{c.ns_slug}.html#{c.anchor}"><code>{html.escape(c.name)}</code></a></td>'
            f'<td class="num">{len(c.subclasses)}</td>'
            f"<td>{sub_links}</td></tr>"
        )

    api_index_body = (
        '<div class="kpi-strip">'
        f'<div class="kpi"><div class="kpi-label">Namespaces</div><div class="kpi-val">{len(ns_list)}</div></div>'
        f'<div class="kpi"><div class="kpi-label">Git Modules</div><div class="kpi-val">{total_mods:,}</div></div>'
        f'<div class="kpi"><div class="kpi-label">Classes</div><div class="kpi-val">{total_classes:,}</div></div>'
        f'<div class="kpi"><div class="kpi-label">Methods + Funcs</div><div class="kpi-val">{total_methods + total_funcs:,}</div></div>'
        "</div>"
        "<p>QuantLib-style static API reference extracted via Python AST from all git-tracked "
        "<code>quantark/**/*.py</code> modules. Select any namespace below to inspect exact class "
        "hierarchies, dataclass fields, enum members, typed method signatures, and docstrings.</p>"
        '<h2 id="namespaces">Namespaces (A–Z)</h2>'
        '<div class="table-wrap"><table>'
        '<thead><tr><th>Namespace</th><th class="num">Modules</th><th class="num">Classes</th>'
        '<th class="num">Methods</th><th class="num">Functions</th></tr></thead>'
        f'<tbody>{"".join(ns_rows)}</tbody></table></div>'
        '<h2 id="class-hierarchy">Class Hierarchy Highlights</h2>'
        '<div class="table-wrap"><table>'
        '<thead><tr><th>Base Class</th><th class="num">Subclasses</th><th>Derived Classes</th></tr></thead>'
        f'<tbody>{"".join(hier_rows)}</tbody></table></div>'
    )

    api_index_html = render_page_shell(
        page_title="API Reference",
        page_code="API",
        active_key="api/index.html",
        root_prefix="../",
        breadcrumb='<a href="../index.html">Wiki</a> / API Reference',
        body_html=api_index_body,
        toc=[(2, "namespaces", "Namespaces (A–Z)"), (2, "class-hierarchy", "Class Hierarchy Highlights")],
        ns_list=ns_list,
        available_letters=available_letters,
        pager_html=(
            '<nav class="pager" aria-label="Navigation">'
            '<a class="pager-link prev" href="../index.html"><div class="pager-dir">← Overview</div>'
            '<div class="pager-title">Wiki Home</div></a>'
            f'<a class="pager-link next" href="{ns_list[0][0]}.html"><div class="pager-dir">First Namespace →</div>'
            f'<div class="pager-title">{html.escape(ns_list[0][1])}</div></a></nav>'
        ),
        built_date=built_date,
        tracked_count=len(tracked_files),
    )
    (api_dir / "index.html").write_text(api_index_html, encoding="utf-8")

    # Pages of namespaces that are gone (a renamed or split package)
    current = {"index.html"} | {f"{slug}.html" for slug, _, _, _ in ns_list}
    for old in sorted(api_dir.glob("*.html")):
        if old.name not in current:
            print(f"Removing api/{old.name}: its namespace no longer exists")
            old.unlink()

    # Pass 4: write one dedicated API Reference HTML page per namespace
    for ns_idx, (slug, disp, n_cls, n_fn) in enumerate(ns_list):
        mods = api_by_ns[slug]
        ns_classes = sorted(
            [c for m in mods for c in m.classes],
            key=lambda c: (c.name.lower(), c.module.lower()),
        )
        ns_funcs = sorted(
            [(fn, m.module, m.rel_path) for m in mods for fn in m.functions],
            key=lambda x: (x[0].name.lower(), x[1].lower()),
        )

        toc_items: list[tuple[int, str, str]] = [
            (2, "interface-index", f"Interface Index ({len(ns_classes) + len(ns_funcs)})"),
        ]
        if ns_classes:
            toc_items.append((2, "classes", f"Classes ({len(ns_classes)})"))
            for c in ns_classes[:80]:
                toc_items.append((3, c.anchor, c.name))
        if ns_funcs:
            toc_items.append((2, "functions", f"Functions ({len(ns_funcs)})"))
            for fn, mod, _ in ns_funcs[:60]:
                f_anc = "sym-" + re.sub(r"[^a-z0-9]+", "-", f"{mod}-{fn.name}".lower()).strip("-")
                toc_items.append((3, f_anc, fn.name))

        # Summary table (QuantLib Class & Function list)
        idx_rows = []
        for c in ns_classes:
            badge = "ENUM" if c.is_enum else ("DATACLASS" if c.is_dataclass else "CLASS")
            idx_rows.append(
                f'<tr><td><a href="#{c.anchor}"><code>{html.escape(c.name)}</code></a></td>'
                f"<td>{badge}</td>"
                f"<td><code>{html.escape(c.module)}</code></td>"
                f"<td>{html.escape(first_doc_line(c.docstring))}</td></tr>"
            )
        for fn, mod, _ in ns_funcs:
            f_anc = "sym-" + re.sub(r"[^a-z0-9]+", "-", f"{mod}-{fn.name}".lower()).strip("-")
            idx_rows.append(
                f'<tr><td><a href="#{f_anc}"><code>{html.escape(fn.name)}</code></a></td>'
                "<td>FUNCTION</td>"
                f"<td><code>{html.escape(mod)}</code></td>"
                f"<td>{html.escape(first_doc_line(fn.docstring))}</td></tr>"
            )

        toolbar = (
            '<div class="api-toolbar">'
            '<input id="api-filter" class="az-filter-input" type="search" '
            f'placeholder="Filter {html.escape(disp)} classes, methods, functions…">'
            '<button class="az-tab active" type="button" data-api-kind="all">All</button>'
            '<button class="az-tab" type="button" data-api-kind="class">Classes</button>'
            '<button class="az-tab" type="button" data-api-kind="dataclass">Dataclasses</button>'
            '<button class="az-tab" type="button" data-api-kind="enum">Enums</button>'
            '<button class="az-tab" type="button" data-api-kind="function">Functions</button>'
            '<button id="expand-all" class="az-tab" type="button">Expand Methods</button>'
            '<button id="collapse-all" class="az-tab" type="button">Collapse</button>'
            "</div>"
        )

        body_parts = [
            toolbar,
            f'<h2 id="interface-index">Interface Index ({len(ns_classes)} classes, {len(ns_funcs)} functions across {len(mods)} modules)</h2>',
            '<div class="table-wrap"><table>'
            "<thead><tr><th>Symbol</th><th>Kind</th><th>Module</th><th>Summary</th></tr></thead>"
            f'<tbody>{"".join(idx_rows)}</tbody></table></div>',
        ]

        if ns_classes:
            body_parts.append(f'<h2 id="classes">Classes &amp; Enums ({len(ns_classes)})</h2>')
            for c in ns_classes:
                body_parts.append(render_class_card(c, class_lookup))

        if ns_funcs:
            body_parts.append(f'<h2 id="functions">Module-Level Functions ({len(ns_funcs)})</h2>')
            for fn, mod, rel_p in ns_funcs:
                f_anc = "sym-" + re.sub(r"[^a-z0-9]+", "-", f"{mod}-{fn.name}".lower()).strip("-")
                body_parts.append(render_func_card(fn, mod, rel_p, f_anc))

        prev_ns = ns_list[ns_idx - 1] if ns_idx > 0 else None
        next_ns = ns_list[ns_idx + 1] if ns_idx + 1 < len(ns_list) else None
        p_parts = []
        if prev_ns:
            p_parts.append(
                f'<a class="pager-link prev" href="{prev_ns[0]}.html"><div class="pager-dir">← Previous Namespace</div>'
                f'<div class="pager-title">{html.escape(prev_ns[1])}</div></a>'
            )
        else:
            p_parts.append(
                '<a class="pager-link prev" href="index.html"><div class="pager-dir">← Directory</div>'
                '<div class="pager-title">API Reference</div></a>'
            )
        if next_ns:
            p_parts.append(
                f'<a class="pager-link next" href="{next_ns[0]}.html"><div class="pager-dir">Next Namespace →</div>'
                f'<div class="pager-title">{html.escape(next_ns[1])}</div></a>'
            )
        else:
            p_parts.append("<div></div>")

        ns_html = render_page_shell(
            page_title=disp,
            page_code=f"API · {slug.upper()}",
            active_key=f"api/{slug}.html",
            root_prefix="../",
            breadcrumb=f'<a href="../index.html">Wiki</a> / <a href="index.html">API Reference</a> / {html.escape(disp)}',
            body_html="\n".join(body_parts),
            toc=toc_items,
            ns_list=ns_list,
            available_letters=available_letters,
            pager_html=f'<nav class="pager" aria-label="Namespace Navigation">{"".join(p_parts)}</nav>',
            built_date=built_date,
            tracked_count=len(tracked_files),
        )
        (api_dir / f"{slug}.html").write_text(ns_html, encoding="utf-8")

    # Pass 5: write dedicated A-Z Navigator page (wiki/az-index.html)
    az_toc: list[tuple[int, str, str]] = []
    az_groups_html = [
        '<div class="az-controls">'
        '<input id="az-filter" class="az-filter-input" type="search" placeholder="Filter A–Z classes, functions, namespaces…">'
        '<button class="az-tab active" type="button" data-kind="all">All</button>'
        '<button class="az-tab" type="button" data-kind="chapter">Chapters</button>'
        '<button class="az-tab" type="button" data-kind="namespace">Namespaces</button>'
        '<button class="az-tab" type="button" data-kind="class">Classes</button>'
        '<button class="az-tab" type="button" data-kind="function">Functions</button>'
        '<button class="az-tab" type="button" data-kind="topic">Topics</button>'
        "</div>"
    ]
    for letter in sorted(grouped_az.keys()):
        slug = f"letter-{letter}"
        az_toc.append((2, slug, f"Letter {letter} ({len(grouped_az[letter])})"))
        rows_html = [
            f'<div class="az-entry" data-kind="{e["kind"]}">'
            f'<a href="{html.escape(e["href"], quote=True)}">{html.escape(e["label"])}</a>'
            f'<span class="az-kind">{html.escape(e["meta"])}</span>'
            "</div>"
            for e in grouped_az[letter]
        ]
        az_groups_html.append(
            f'<section id="{slug}" class="az-group">'
            f'<h2 class="az-group-head">{html.escape(letter)}</h2>'
            f'<div class="az-grid">{"".join(rows_html)}</div>'
            "</section>"
        )

    az_html = render_page_shell(
        page_title="A–Z Alphabetical Navigator",
        page_code="A-Z",
        active_key="az-index.html",
        root_prefix="",
        breadcrumb='<a href="index.html">Wiki</a> / A–Z Navigator',
        body_html="\n".join(az_groups_html),
        toc=az_toc,
        ns_list=ns_list,
        available_letters=available_letters,
        pager_html=(
            '<nav class="pager" aria-label="Navigation">'
            '<a class="pager-link prev" href="index.html"><div class="pager-dir">← Start</div>'
            '<div class="pager-title">Overview</div></a>'
            '<a class="pager-link next" href="api/index.html"><div class="pager-dir">API →</div>'
            '<div class="pager-title">API Reference</div></a></nav>'
        ),
        built_date=built_date,
        tracked_count=len(tracked_files),
    )
    (WIKI_DIR / "az-index.html").write_text(az_html, encoding="utf-8")

    print(
        f"Built {len(rendered_pages) + 1} wiki pages + {len(ns_list) + 1} API pages "
        f"({total_classes:,} classes, {total_methods:,} methods, {total_funcs:,} functions, "
        f"{len(sorted_az):,} A-Z entries)."
    )


if __name__ == "__main__":
    main()
