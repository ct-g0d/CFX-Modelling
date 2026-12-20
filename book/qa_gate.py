#!/usr/bin/env python3
"""Deterministic regex & budget gate for LLM Theory and Biography (v2.0)."""

import json
import re
import sys
from pathlib import Path

SLOP_WORDS = [
    r"\bdelve[sd]?\b", r"\btapestry\b", r"\bpivotal\b", r"\btestament\b",
    r"\bunderscore[sd]?\b", r"\bleverage[sd]?\b", r"\bharness(?:ed|ing)?\b",
    r"\bembark(?:ed|ing)?\b", r"\bfoster(?:ed|ing)?\b", r"\bnavigate[sd]?\b",
    r"\bunlock(?:ed|ing)?\b", r"\bcrucial(?:ly)?\b", r"\brobust(?:ly)?\b",
    r"\bseamless(?:ly)?\b", r"\bvibrant\b", r"\brealm\b", r"\blandscape\b",
    r"\bintricate(?:ly)?\b", r"\bmeticulous(?:ly)?\b", r"\bcomprehensive(?:ly)?\b",
    r"\bmultifaceted\b", r"\bparadigm\b", r"\bsynergy\b", r"\bquietly\b",
    r"\bfurthermore\b", r"\bbeacon\b", r"\bcrucible\b", r"\bstark(?:ly)?\b",
    r"\bprofound(?:ly)?\b", r"\bunprecedented\b",
]

ANTITHESIS_PATTERNS = [
    r"(?i)\bit(?:'s| is) not (?:just |merely |only )?[^.?!]{3,60}[—–-]{1,2}\s*it(?:'s| is)\b",
    r"(?i)\bnot merely [^,]{3,45}, but\b",
    r"\bThe (?:result|catch|twist|irony|verdict)\?\s+[A-Z]",
]


def audit_chunk(text: str, part: str, min_w: int, max_w: int) -> dict:
    words = len(re.findall(r"\b\w+\b", text))
    em_dashes = text.count("—") + text.count("--")
    em_per_1k = (em_dashes / max(words, 1)) * 1000
    hits_slop = [p for p in SLOP_WORDS if re.search(p, text, re.I)]
    hits_anti = [p for p in ANTITHESIS_PATTERNS if re.search(p, text)]
    epistemic_tags = len(re.findall(r"\[(Confirmed|Disputed/Allegation|Rumor/Unverified)\]", text))
    issues = []
    if not (min_w <= words <= max_w):
        issues.append(f"WORD_COUNT_OUT_OF_BUDGET: {words} (target {min_w}-{max_w})")
    if em_per_1k > 3.0:
        issues.append(f"EM_DASH_SPIKE: {em_dashes} ({em_per_1k:.1f}/1k words > 3.0)")
    if hits_slop:
        issues.append(f"SLOP_WORDS: {hits_slop}")
    if hits_anti:
        issues.append(f"ANTITHESIS_OR_RHETORICAL_TELL: {len(hits_anti)} match(es)")
    if part == "Part II" and epistemic_tags > 0:
        issues.append(f"RAW_EPISTEMIC_BRACKETS_IN_PROSE: {epistemic_tags} (express certainty naturally in prose, no bracket tags)")
    return {
        "pass": len(issues) == 0,
        "words": words,
        "em_dashes": em_dashes,
        "em_per_1k": round(em_per_1k, 2),
        "epistemic_tags": epistemic_tags,
        "issues": issues,
    }


def main() -> int:
    if len(sys.argv) < 5:
        print("Usage: python book/qa_gate.py <path> <Part I|Part II> <min_w> <max_w>")
        return 2
    path = Path(sys.argv[1])
    part = sys.argv[2]
    min_w = int(sys.argv[3])
    max_w = int(sys.argv[4])
    text = path.read_text(encoding="utf-8")
    result = audit_chunk(text, part, min_w, max_w)
    result["file"] = str(path)
    print(json.dumps(result, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
