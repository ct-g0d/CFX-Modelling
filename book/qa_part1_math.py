#!/usr/bin/env python3
"""Validate enriched Part I chapters (KaTeX syntax, equations, callouts, tables, cleanliness)."""

from __future__ import annotations

import json
import pathlib
import re
import sys

import build_pdf


def check_chapter(ch_num: int) -> dict:
    path = pathlib.Path(f"book/chapters/ch{ch_num:02d}.md")
    txt = path.read_text(encoding="utf-8")
    words = len(re.findall(r"\b\w+\b", txt))
    em_dashes = txt.count("—") + len(re.findall(r"(?<!<!)(?<!-)\-\-(?!>)", txt))
    # Remove HTML comments before checking `--`
    no_comments = re.sub(r"<!--[\s\S]*?-->", "", txt)
    em_dashes = no_comments.count("—") + len(re.findall(r"(?<!-)\-\-(?!-)", no_comments))

    display_eqs = len(re.findall(r"\$\$[\s\S]*?\$\$", txt)) + len(re.findall(r"\\\[[\s\S]*?\\\]", txt))
    inline_eqs = len(re.findall(r"\\\([\s\S]*?\\\)", txt))
    grab_a_pen = len(re.findall(r"^>\s*\*\*GRAB A PEN:", txt, re.M | re.I))
    optional_deriv = len(re.findall(r"^>\s*\*\*OPTIONAL:", txt, re.M | re.I))
    eng_notes = len(re.findall(r"^>\s*\*\*(?:ENGINEERING NOTE|WARNING|MATH CHECK|SIDEBAR):", txt, re.M | re.I))
    tables = len(re.findall(r"^\|\s*:?---+", txt, re.M))
    figs = re.findall(r"<!--\s*FIG:([a-z0-9_-]+)\s*-->", txt, re.I)

    # Check accidental single-$ math leaks (ignore currency like $50, $1.2B, $0.01)
    dollar_math = []
    for idx, line in enumerate(no_comments.splitlines(), 1):
        stripped = re.sub(r"\$\$[\s\S]*?\$\$", "", line)
        for m in re.findall(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)", stripped):
            if any(c in m for c in ("\\", "^", "_", "{", "}", "=")):
                dollar_math.append((idx, m[:40]))

    ch = build_pdf.parse_chapter(ch_num)
    _, kstats = build_pdf.prerender_katex_html(ch.body_html)

    # Check KaTeX error spans (katex-error class)
    rendered, _ = build_pdf.prerender_katex_html(ch.body_html)
    katex_err_spans = rendered.count("katex-error")

    issues = []
    if em_dashes > 0:
        issues.append(f"EM_DASHES:{em_dashes}")
    if kstats.get("errorCount", 0) > 0 or katex_err_spans > 0:
        issues.append(f"KATEX_ERRORS:{kstats.get('errorCount', 0)}/{katex_err_spans}")
    if dollar_math:
        issues.append(f"SINGLE_DOLLAR_MATH:{dollar_math[:3]}")
    min_w = 4500 if ch_num == 12 else 5800
    if words < min_w:
        issues.append(f"UNDER_WORDS:{words}<{min_w}")
    if ch_num != 12 and display_eqs < 10:
        issues.append(f"LOW_DISPLAY_EQS:{display_eqs}<10")
    if grab_a_pen < 2:
        issues.append(f"LOW_GRAB_A_PEN:{grab_a_pen}<2")

    return {
        "chapter": ch_num,
        "pass": len(issues) == 0,
        "words": words,
        "display_eqs": display_eqs,
        "inline_eqs": inline_eqs,
        "katex_rendered": kstats,
        "katex_error_spans": katex_err_spans,
        "grab_a_pen": grab_a_pen,
        "optional": optional_deriv,
        "notes_sidebars": eng_notes,
        "tables": tables,
        "figs": figs,
        "em_dashes": em_dashes,
        "issues": issues,
    }


if __name__ == "__main__":
    nums = [int(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else list(range(1, 13))
    all_ok = True
    for n in nums:
        r = check_chapter(n)
        print(json.dumps(r))
        if not r["pass"]:
            all_ok = False
    sys.exit(0 if all_ok else 1)
