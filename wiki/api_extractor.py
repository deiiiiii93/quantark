#!/usr/bin/env python3
"""Static AST extractor for QuantArk's git-tracked Python API surface.

Parses git-tracked `quantark/**/*.py` files without importing them, extracting:
- Module docstrings and `__all__` exports
- Public classes: bases, decorators, docstring, fields/enum members, public methods
- Public module-level functions: exact typed signatures, decorators, docstrings
- Cross-codebase inheritance map (base -> subclasses) like QuantLib's Doxygen docs
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FieldSpec:
    name: str
    annotation: str
    default: str


@dataclass
class FuncSpec:
    name: str
    signature: str
    returns: str
    decorators: list[str]
    docstring: str
    lineno: int
    is_async: bool = False


@dataclass
class ClassSpec:
    name: str
    module: str
    rel_path: str
    lineno: int
    bases: list[str]
    decorators: list[str]
    docstring: str
    is_enum: bool
    is_dataclass: bool
    fields: list[FieldSpec] = field(default_factory=list)
    methods: list[FuncSpec] = field(default_factory=list)
    subclasses: list[tuple[str, str]] = field(default_factory=list)  # (class_name, anchor_href)
    ns_slug: str = ""
    anchor: str = ""


@dataclass
class ModuleSpec:
    module: str
    rel_path: str
    ns_slug: str
    docstring: str
    exports: list[str]
    classes: list[ClassSpec] = field(default_factory=list)
    functions: list[FuncSpec] = field(default_factory=list)


def _safe_unparse(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _format_args(args: ast.arguments) -> str:
    parts: list[str] = []

    def fmt_arg(arg: ast.arg, default: ast.AST | None = None) -> str:
        s = arg.arg
        ann = _safe_unparse(arg.annotation)
        if ann:
            s += f": {ann}"
        if default is not None:
            d = _safe_unparse(default)
            if len(d) > 48:
                d = d[:45] + "..."
            s += f" = {d}"
        return s

    pos_all = list(args.posonlyargs) + list(args.args)
    n_pos = len(pos_all)
    n_def = len(args.defaults)
    defaults_padded: list[ast.AST | None] = [None] * (n_pos - n_def) + list(args.defaults)

    for idx, (a, d) in enumerate(zip(pos_all, defaults_padded)):
        parts.append(fmt_arg(a, d))
        if args.posonlyargs and idx == len(args.posonlyargs) - 1:
            parts.append("/")

    if args.vararg:
        s = "*" + args.vararg.arg
        ann = _safe_unparse(args.vararg.annotation)
        if ann:
            s += f": {ann}"
        parts.append(s)
    elif args.kwonlyargs:
        parts.append("*")

    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(fmt_arg(a, d))

    if args.kwarg:
        s = "**" + args.kwarg.arg
        ann = _safe_unparse(args.kwarg.annotation)
        if ann:
            s += f": {ann}"
        parts.append(s)

    return ", ".join(parts)


def _extract_func(node: ast.FunctionDef | ast.AsyncFunctionDef) -> FuncSpec:
    decorators = [_safe_unparse(d) for d in node.decorator_list]
    sig = f"({ _format_args(node.args) })"
    ret = _safe_unparse(node.returns)
    doc = ast.get_docstring(node) or ""
    return FuncSpec(
        name=node.name,
        signature=sig,
        returns=ret,
        decorators=decorators,
        docstring=doc,
        lineno=node.lineno,
        is_async=isinstance(node, ast.AsyncFunctionDef),
    )


def _extract_all(tree: ast.Module) -> list[str]:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        return [
                            elt.value
                            for elt in node.value.elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        ]
    return []


def namespace_for_path(rel_path: str) -> tuple[str, str]:
    """Return (slug, display_name) for a git-tracked quantark/**/*.py path."""
    parts = rel_path.split("/")
    if len(parts) < 3:
        return ("core", "quantark")
    top = parts[1]
    if top == "asset" and len(parts) >= 4:
        asset_cls = parts[2]
        if asset_cls == "equity" and len(parts) >= 5:
            sub = parts[3]
            if sub == "engine":
                # one page per engine family: the whole engine tree on one page was 1.5 MB
                if len(parts) >= 6:
                    return (f"asset-equity-engine-{parts[4]}", f"quantark.asset.equity.engine.{parts[4]}")
                return ("asset-equity-engine", "quantark.asset.equity.engine")
            if sub == "product":
                return ("asset-equity-product", "quantark.asset.equity.product")
        return (f"asset-{asset_cls}", f"quantark.asset.{asset_cls}")
    if top == "asset":
        return ("asset-core", "quantark.asset")
    return (top, f"quantark.{top}")


def _make_anchor(module: str, name: str) -> str:
    raw = f"{module}-{name}".lower()
    return "sym-" + re.sub(r"[^a-z0-9]+", "-", raw).strip("-")


def extract_api(repo_root: Path, tracked_files: set[str]) -> dict[str, list[ModuleSpec]]:
    """Extract API specs grouped by namespace slug from git-tracked quantark/**/*.py."""
    by_ns: dict[str, list[ModuleSpec]] = defaultdict(list)
    all_classes: list[ClassSpec] = []

    py_files = sorted(
        f for f in tracked_files if f.startswith("quantark/") and f.endswith(".py")
    )

    for rel_path in py_files:
        # Skip internal private modules like _compat.py or __main__.py unless __init__.py
        base_name = Path(rel_path).name
        if base_name.startswith("_") and base_name != "__init__.py":
            continue

        full_path = repo_root / rel_path
        if not full_path.exists():
            continue

        try:
            source = full_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel_path)
        except (SyntaxError, UnicodeDecodeError):
            continue

        mod_name = rel_path[:-3].replace("/", ".")
        if mod_name.endswith(".__init__"):
            mod_name = mod_name[: -len(".__init__")]

        ns_slug, _ = namespace_for_path(rel_path)
        mod_doc = ast.get_docstring(tree) or ""
        exports = _extract_all(tree)

        classes: list[ClassSpec] = []
        functions: list[FuncSpec] = []

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                if node.name.startswith("_"):
                    continue
                bases = [_safe_unparse(b) for b in node.bases]
                decs = [_safe_unparse(d) for d in node.decorator_list]
                is_enum = any(
                    b.endswith(("Enum", "IntEnum", "StrEnum", "Flag")) for b in bases
                )
                is_dc = any("dataclass" in d for d in decs)
                doc = ast.get_docstring(node) or ""

                fields: list[FieldSpec] = []
                methods: list[FuncSpec] = []

                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        fname = item.target.id
                        if not fname.startswith("_"):
                            default_val = _safe_unparse(item.value)
                            if len(default_val) > 48:
                                default_val = default_val[:45] + "..."
                            fields.append(
                                FieldSpec(
                                    name=fname,
                                    annotation=_safe_unparse(item.annotation),
                                    default=default_val,
                                )
                            )
                    elif is_enum and isinstance(item, ast.Assign):
                        for t in item.targets:
                            if isinstance(t, ast.Name) and not t.id.startswith("_"):
                                val = _safe_unparse(item.value)
                                if len(val) > 48:
                                    val = val[:45] + "..."
                                fields.append(FieldSpec(name=t.id, annotation="", default=val))
                    elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if item.name.startswith("_") and item.name not in ("__init__", "__call__"):
                            continue
                        methods.append(_extract_func(item))

                cls_spec = ClassSpec(
                    name=node.name,
                    module=mod_name,
                    rel_path=rel_path,
                    lineno=node.lineno,
                    bases=bases,
                    decorators=decs,
                    docstring=doc,
                    is_enum=is_enum,
                    is_dataclass=is_dc,
                    fields=fields,
                    methods=methods,
                    ns_slug=ns_slug,
                    anchor=_make_anchor(mod_name, node.name),
                )
                classes.append(cls_spec)
                all_classes.append(cls_spec)

            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                functions.append(_extract_func(node))

        if classes or functions:
            by_ns[ns_slug].append(
                ModuleSpec(
                    module=mod_name,
                    rel_path=rel_path,
                    ns_slug=ns_slug,
                    docstring=mod_doc,
                    exports=exports,
                    classes=classes,
                    functions=functions,
                )
            )

    # Build cross-codebase inheritance index (base simple name -> subclass specs)
    by_simple_name: dict[str, list[ClassSpec]] = defaultdict(list)
    for c in all_classes:
        by_simple_name[c.name].append(c)

    sub_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for c in all_classes:
        href = f"{c.ns_slug}.html#{c.anchor}"
        for base in c.bases:
            simple_base = base.split(".")[-1].split("[")[0]
            if simple_base in by_simple_name and simple_base != c.name:
                sub_map[simple_base].append((c.name, href))

    for c in all_classes:
        if c.name in sub_map:
            c.subclasses = sorted(set(sub_map[c.name]), key=lambda x: x[0].lower())

    return dict(by_ns)
