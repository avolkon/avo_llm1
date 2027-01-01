#!/usr/bin/env python3
"""Выносит тяжёлые методы LocalVLM в функции модуля."""

from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "src" / "avo_llm1" / "vlm.py"
NAMES = ("_forward_generate", "_generate_one", "label_cards")


def _header_lines(seg: str) -> list[str]:
    hdr: list[str] = []
    for ln in seg.splitlines():
        hdr.append(ln)
        if ln.rstrip().endswith(":"):
            break
    return hdr


def _mod_name(name: str) -> str:
    return "_vlm_" + name.lstrip("_")


def _wrapper(name: str, seg: str) -> str:
    mname = _mod_name(name)
    body = f'        """Обёртка {mname}."""\n'
    if name == "_forward_generate":
        body += f"        return {mname}(self, image, prompt, max_new_tokens)\n"
    elif name == "_generate_one":
        body += (
            f"        return {mname}(\n"
            f"            self,\n"
            f"            image,\n"
            f"            prompt,\n"
            f"            max_new_tokens=max_new_tokens,\n"
            f"            scales=scales,\n"
            f"        )\n"
        )
    else:
        body += (
            f"        return {mname}(\n"
            f"            self,\n"
            f"            cards,\n"
            f"            vocabs,\n"
            f"            cache_dir,\n"
            f"            reference_mode=reference_mode,\n"
            f"            purpose=purpose,\n"
            f"            prompt_id=prompt_id,\n"
            f"        )\n"
        )
    hdr = ["    " + ln.strip() for ln in _header_lines(seg) if ln.strip()]
    return "\n".join(hdr) + "\n" + body + "\n"


def _to_module_fn(name: str, seg: str) -> str:
    colon = seg.index(":")
    header = seg[: colon + 1]
    mname = _mod_name(name)
    header = re.sub(
        r"def\s+" + re.escape(name) + r"\s*\(\s*self\s*,?",
        f"def {mname}(vlm: LocalVLM,",
        header,
        count=1,
        flags=re.DOTALL,
    )
    header = re.sub(
        r"def\s+" + re.escape(name) + r"\s*\(\s*\n\s*self\s*,\s*\n",
        f"def {mname}(vlm: LocalVLM,\n",
        header,
        count=1,
    )
    header = header.lstrip()
    rest = textwrap.dedent(seg[colon + 1 :])
    text = header + "\n" + rest.replace("self.", "vlm.")
    return text.rstrip() + "\n"


def main() -> None:
    source = PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LocalVLM"
    )
    by_name = {
        n.name: n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name in NAMES
    }
    lines = source.splitlines(keepends=True)
    spans = sorted(
        (by_name[n].lineno - 1, by_name[n].end_lineno, n) for n in NAMES
    )
    mods: list[str] = []
    spans_rev = sorted(spans, key=lambda t: t[0], reverse=True)
    out = list(lines)
    for start, end, name in spans_rev:
        seg = ast.get_source_segment(source, by_name[name])
        if not seg:
            raise ValueError(name)
        wrap = _wrapper(name, seg)
        mods.insert(0, _to_module_fn(name, seg))
        out[start:end] = [wrap]
    text = "".join(out)
    anchor = "\ndef _parse_json_slots"
    text = text.replace(anchor, "\n\n" + "\n".join(mods) + anchor, 1)
    ast.parse(text)
    PATH.write_text(text, encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()