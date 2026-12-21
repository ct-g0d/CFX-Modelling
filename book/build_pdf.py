#!/usr/bin/env python3
"""
Build the Paper Edition PDF of *Math in Advanced* matching the exact
CFX Paper Edition visual system from `ai-course/tools/build_pdf.py`:

  - Pure #ffffff canvas, warm #c4bfb7 / #969087 hairlines, e-ink calibrated
  - 210mm x 280mm trim with Kindle Scribe YJ_Core 1:1 RGB(253,253,253) anchor frame
  - DM Sans / local Inter + IBM Plex Mono (tabular numerals)
  - Bayer-4x4 dithered twin crossing wave cover graphic + CFX mark
  - Real KaTeX pre-rendering via local `ai-course/assets/katex/katex.min.js`
  - Sleek hairline TOC (Roman front matter, Arabic body starting at Part I)
  - Airy Part I / Part II dividers with chapter tables
  - Chapter openers with bronze tab + 2-column clickable section outline
  - Full `.blk`, `.deep-dive`, and `.tbl` styling ready for derivations & examples
  - Top/bottom running hairlines, Roman/Arabic PDF Page Labels, 3-level bookmarks
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import markdown
from bs4 import BeautifulSoup
import pymupdf


BOOK_DIR = Path(__file__).resolve().parent
REPO_ROOT = BOOK_DIR.parent
AI_COURSE_DIR = REPO_ROOT / "ai-course"
CHAPTERS_DIR = BOOK_DIR / "chapters"
OUT_PDF = BOOK_DIR / "Math in Advanced.pdf"
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

PARTS = [
    (1, "Part I", "Linear Theory Spine"),
    (2, "Part II", "Narrative Biography"),
]
PART_BY_ID = {p[0]: p for p in PARTS}


@dataclass
class SectionInfo:
    id: str
    title: str
    title_html: str


@dataclass
class ChapterInfo:
    id: str
    number: int
    num_str: str
    label: str
    part: int
    title: str
    word_count: int
    body_html: str
    sections: list[SectionInfo] = field(default_factory=list)


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    for cmd in ("chrome", "google-chrome", "chromium", "msedge"):
        found = shutil.which(cmd)
        if found:
            return found
    raise RuntimeError("No Chrome or Edge executable found for headless PDF rendering.")


def run_hidden(cmd: list[str], input_text: str | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        input=input_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        cwd=str(cwd) if cwd else None,
        creationflags=CREATE_NO_WINDOW,
        check=False,
    )


def render_inline_md(text: str) -> str:
    """Render inline backticks, bold, and italics without triggering block/list parsing."""
    code_slots: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        code_slots.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"@@CODE{len(code_slots) - 1}@@"

    s = re.sub(r"`([^`]+)`", _stash_code, text)
    s = html.escape(s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    for idx, snippet in enumerate(code_slots):
        s = s.replace(f"@@CODE{idx}@@", snippet)
    return s


def prerender_katex_html(html_text: str) -> tuple[str, dict[str, int]]:
    """Pre-render $$...$$, \\[...\\], and \\(...\\) expressions via local KaTeX in Node."""
    katex_js = AI_COURSE_DIR / "assets" / "katex" / "katex.min.js"
    if not katex_js.is_file():
        raise FileNotFoundError(f"Local KaTeX not found at {katex_js}")

    js = r"""
const fs = require('fs');
const katex = require(process.argv[1]);
const input = fs.readFileSync(0, 'utf8');

const protectedBlocks = [];
const placeholderPrefix = '\uE000PROTECTED_';
let safe = input.replace(/<(pre|code|script|style|svg)\b[^>]*>[\s\S]*?<\/\1>/gi, (m) => {
  const idx = protectedBlocks.length;
  protectedBlocks.push(m);
  return placeholderPrefix + idx + '\uE001';
});

let displayCount = 0;
let inlineCount = 0;
let errorCount = 0;

function renderExpr(expr, displayMode) {
  const decoded = expr
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'");
  try {
    return katex.renderToString(decoded, {
      displayMode,
      output: 'html',
      throwOnError: false,
      strict: false,
      trust: false
    });
  } catch (err) {
    errorCount++;
    return expr;
  }
}

safe = safe.replace(/\$\$([\s\S]*?)\$\$/g, (_, expr) => {
  displayCount++;
  return '<div class="katex-block-wrap">' + renderExpr(expr, true) + '</div>';
});

safe = safe.replace(/\\\[([\s\S]*?)\\\]/g, (_, expr) => {
  displayCount++;
  return '<div class="katex-block-wrap">' + renderExpr(expr, true) + '</div>';
});

safe = safe.replace(/\\\(([\s\S]*?)\\\)/g, (_, expr) => {
  inlineCount++;
  return renderExpr(expr, false);
});

const restored = safe.replace(/\uE000PROTECTED_(\d+)\uE001/g, (_, idx) => protectedBlocks[Number(idx)]);
process.stderr.write(JSON.stringify({ displayCount, inlineCount, errorCount }));
process.stdout.write(restored);
"""
    proc = run_hidden(["node", "-e", js, str(katex_js)], input_text=html_text)
    if proc.returncode != 0:
        raise RuntimeError(f"KaTeX pre-rendering failed:\n{proc.stderr}")
    stats = json.loads(proc.stderr.strip() or "{}")
    return proc.stdout, stats


def glue_inline_katex_punct(html_str: str) -> str:
    """Keep short inline KaTeX formulas glued to immediately following punctuation."""
    soup = BeautifulSoup(html_str, "html.parser")
    changed = False
    for kspan in list(soup.find_all("span", class_="katex")):
        if kspan.find_parent(class_="katex-display"):
            continue
        if len(kspan.get_text(strip=True)) > 24:
            continue
        nxt = kspan.next_sibling
        if not isinstance(nxt, str):
            continue
        m = re.match(r"^([.,;:!?)\]]+)(.*)", str(nxt), re.S)
        if not m:
            continue
        punct, rest = m.group(1), m.group(2)
        wrap = soup.new_tag("span")
        wrap["class"] = ["k-keep"]
        kspan.insert_before(wrap)
        wrap.append(kspan.extract())
        wrap.append(punct)
        if rest:
            nxt.replace_with(rest)
        else:
            nxt.extract()
        changed = True
    return str(soup) if changed else html_str


def build_bayer_cover_svg() -> str:
    """
    Signature CFX Bayer-4x4 dithered twin crossing wave artwork
    in charcoal (#20201e) and warm bronze (#806047) on pure white.
    """
    bayer4 = [
        [0, 8, 2, 10],
        [12, 4, 14, 6],
        [3, 11, 1, 9],
        [15, 7, 13, 5],
    ]
    cols, rows = 160, 76
    cell = 3.5
    w, h = cols * cell, rows * cell

    rects_ink = []
    rects_bronze = []
    for r in range(rows):
        y_n = r / (rows - 1)
        for c in range(cols):
            x_n = c / (cols - 1)
            ridge1 = 0.24 + 0.14 * math.sin(x_n * 4.4 + 0.3) + 0.42 * (x_n ** 1.15)
            ridge2 = 0.78 - 0.15 * math.cos(x_n * 4.8 - 0.5) - 0.40 * (x_n ** 1.1)
            d1 = abs(y_n - ridge1)
            d2 = abs(y_n - ridge2)
            val1 = math.exp(-((d1 / 0.155) ** 2))
            val2 = math.exp(-((d2 / 0.145) ** 2)) * 0.90
            edge = math.sin(math.pi * x_n) ** 0.18
            v1 = val1 * edge
            v2 = val2 * edge
            th = (bayer4[r % 4][c % 4] + 0.5) / 16.0
            dot = 2.05
            px = c * cell + (cell - dot) * 0.5
            py = r * cell + (cell - dot) * 0.5
            if v1 > th and v1 >= v2:
                rects_ink.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{dot}" height="{dot}"/>')
            elif v2 > th:
                rects_bronze.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{dot}" height="{dot}"/>')

    return f"""
<svg viewBox="0 0 {w:.1f} {h:.1f}" width="100%" xmlns="http://www.w3.org/2000/svg" shape-rendering="crispEdges">
  <g fill="#20201e">{"".join(rects_ink)}</g>
  <g fill="#806047">{"".join(rects_bronze)}</g>
</svg>
"""


def render_viz_softmax() -> str:
    tokens = [
        ('"cat"', 3.2), ('"dog"', 2.5), ('"fox"', 1.4),
        ('"robot"', 0.5), ('"moon"', -0.2), ('"chair"', -1.1),
    ]
    panels = []
    for label, temp in [("T = 0.40 · Sharp", 0.40), ("T = 1.00 · Standard", 1.00), ("T = 1.80 · Flat", 1.80)]:
        scaled = [z / temp for _, z in tokens]
        mx = max(scaled)
        exps = [math.exp(v - mx) for v in scaled]
        s = sum(exps)
        probs = [e / s for e in exps]
        cum, kept, in_nuc = 0.0, 0, []
        for idx, p in enumerate(probs):
            keep = (idx == 0) or (cum < 0.90 - 1e-9)
            if keep:
                kept += 1
            cum += p
            in_nuc.append(keep)
        H = -sum(p * math.log2(p) for p in probs if p > 1e-12)
        eff = 2 ** H
        rows_html = []
        for (tok, _), p, keep in zip(tokens, probs, in_nuc):
            pct = p * 100
            cut_cls = "" if keep else " cut"
            rows_html.append(
                f'<div class="vp-bar-row{cut_cls}">'
                f'<span class="vp-tok">{html.escape(tok)}</span>'
                f'<div class="vp-track"><div class="vp-fill" style="width:{max(pct, 1.0):.1f}%"></div></div>'
                f'<span class="vp-pct">{pct:4.1f}%</span></div>'
            )
        panels.append(
            f'<div class="vp-col"><div class="vp-col-head">{label}</div>'
            f'<div class="vp-bars">{"".join(rows_html)}</div>'
            f'<div class="vp-mini-stats"><span>H <b>{H:.2f}b</b></span>'
            f'<span>2<sup>H</sup> <b>{eff:.2f}</b></span><span>Kept <b>{kept}/6</b></span></div></div>'
        )
    return (
        '<figure class="viz-plate"><figcaption class="vp-head"><div class="vp-head-top">'
        '<span class="vp-fig">Figure 1.1</span>'
        '<span class="vp-title">Softmax Temperature &amp; Top-p Nucleus Sampling</span>'
        '<span class="vp-meta">p = 0.90 · 6 candidate tokens</span></div>'
        '<span class="vp-sub">Prompt: "The curious ___ jumped over the wall." Raw logits: cat (3.2), dog (2.5), fox (1.4), robot (0.5), moon (−0.2), chair (−1.1). Muted bars fall outside the 90% nucleus.</span>'
        f'</figcaption><div class="vp-body vp-grid-3">{"".join(panels)}</div></figure>'
    )


def render_viz_attention() -> str:
    toks = ["The", "cat", "sat", "on", "it"]
    base = [
        [1.1, 0.2, -0.3, 0.1, 0.0],
        [0.5, 1.2, 0.4, -0.2, 0.6],
        [0.2, 1.3, 0.9, 0.3, 0.1],
        [0.1, 0.4, 1.1, 0.8, 0.2],
        [0.3, 1.6, 0.5, 0.2, 0.7],
    ]
    dk = 64

    def build_matrix(scaled: bool, title: str) -> str:
        mult = 1.0 if scaled else math.sqrt(dk)
        head = "<tr><th>Q \\ K</th>" + "".join(f"<th>{t}</th>" for t in toks) + "</tr>"
        rows, last_row_H, last_row_w = [], 0.0, []
        for i, qtok in enumerate(toks):
            scores = [-1e9 if j > i else base[i][j] * mult for j in range(len(toks))]
            mx = max(scores[: i + 1])
            exps = [0.0 if j > i else math.exp(scores[j] - mx) for j in range(len(toks))]
            s = sum(exps)
            w = [None if j > i else exps[j] / s for j in range(len(toks))]
            if i == 4:
                last_row_H = -sum(v * math.log2(v) for v in w if v and v > 1e-12)
                last_row_w = [v or 0.0 for v in w]
            cells = []
            for v in w:
                if v is None:
                    cells.append('<td class="vp-masked">–</td>')
                else:
                    alpha = min(0.46, 0.03 + v * 0.44)
                    bg = f"rgba(128, 96, 71, {alpha:.2f})" if scaled else f"rgba(184, 93, 59, {alpha:.2f})"
                    bold = f' style="font-weight:600;background:{bg}"' if v >= 0.35 else f' style="background:{bg}"'
                    cells.append(f"<td{bold}>{v:.2f}</td>")
            sel = ' class="vp-row-hi"' if i == 4 else ""
            rows.append(f'<tr{sel}><th class="vp-rq">{qtok}</th>{"".join(cells)}</tr>')
        cap_text = (
            f'Variance stays O(1); query "it" distributes mass across "cat" ({last_row_w[1]:.2f}), "it" ({last_row_w[4]:.2f}), and "sat" ({last_row_w[2]:.2f}), preserving gradients.'
            if scaled
            else f'Without 1/√d<sub>k</sub> scaling, dot products inflate by √d<sub>k</sub> and softmax collapses onto "cat" ({last_row_w[1]:.2f}), starving gradients.'
        )
        return (
            f'<div class="vp-col"><div class="vp-col-head">{title}</div>'
            f'<table class="vp-mat"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'
            f'<p class="vp-cap">{cap_text} Row "it" entropy: <b>{last_row_H:.2f} bits</b>.</p></div>'
        )

    left = build_matrix(True, "Scaled Causal Attention (÷ √d<sub>k</sub>, d<sub>k</sub> = 64)")
    right = build_matrix(False, "Unscaled Causal Attention (d<sub>k</sub> = 64)")
    return (
        '<figure class="viz-plate"><figcaption class="vp-head"><div class="vp-head-top">'
        '<span class="vp-fig">Figure 2.1</span>'
        '<span class="vp-title">Scaled Dot-Product Attention &amp; Causal Masking</span>'
        '<span class="vp-meta">d<sub>k</sub> = 64 · causal lower triangle</span></div>'
        '<span class="vp-sub">Causal attention weights on "The cat sat on it" with and without 1/√d<sub>k</sub> variance stabilization (hatched cells are masked to −∞).</span>'
        f'</figcaption><div class="vp-body vp-grid-2">{left}{right}</div></figure>'
    )


def render_viz_vram() -> str:
    P, ctx_k = 7.0, 8.0
    L = round(16 + 16 * (P / 7.0) ** 0.6)
    d = max(512, round(math.sqrt(0.92 * P * 1e9 / (12 * L)) / 128) * 128)
    scenarios = [
        ("Full Training · bf16 weights + fp32 AdamW", [
            ("Weights (bf16)", P * 2.0, "#20201e"),
            ("Gradients (bf16)", P * 2.0, "#806047"),
            ("AdamW states (fp32)", P * 12.0, "#b85d3b"),
            ("Activations (ckpt)", (2 * L * (ctx_k * 1024) * d) / 1e9, "#b07312"),
        ]),
        ("Inference · bf16 weights + 4:1 GQA KV cache", [
            ("Weights (bf16)", P * 2.0, "#20201e"),
            ("KV cache (bf16, GQA)", (2 * L * (d / 4) * (ctx_k * 1024) * 2) / 1e9, "#4f8c1f"),
            ("Runtime buffer", max(0.8, P * 2.0 * 0.08), "#806047"),
        ]),
        ("Inference · int4 weights + 4:1 GQA KV cache", [
            ("Weights (int4)", P * 0.55, "#20201e"),
            ("KV cache (bf16, GQA)", (2 * L * (d / 4) * (ctx_k * 1024) * 2) / 1e9, "#4f8c1f"),
            ("Runtime buffer", max(0.8, P * 0.55 * 0.08), "#806047"),
        ]),
    ]
    gpus = [("RTX 4090 · 24 GB", 24), ("A6000 / L40 · 48 GB", 48), ("H100 · 80 GB", 80)]
    blocks = []
    for title, parts in scenarios:
        tot = sum(gb for _, gb, _ in parts)
        tot_disp = sum(round(gb, 1) for _, gb, _ in parts)
        segs = "".join(f'<div class="vp-seg" style="width:{gb / tot * 100:.2f}%;background:{col}"></div>' for _, gb, col in parts)
        leg = "".join(f'<span class="vp-leg"><i style="background:{col}"></i>{name} <b>{gb:.1f} GB</b></span>' for name, gb, col in parts)
        badges = "".join(f'<span class="vp-gpu {"fit" if tot <= cap * 0.94 else "oom"}">{gname} · <b>{"Fits" if tot <= cap * 0.94 else "OOM"}</b></span>' for gname, cap in gpus)
        blocks.append(
            f'<div class="vp-vram-row"><div class="vp-vram-top"><span class="vp-vram-lbl">{title}</span>'
            f'<span class="vp-vram-tot">{tot_disp:.1f} GB</span></div>'
            f'<div class="vp-stack">{segs}</div><div class="vp-leg-row">{leg}</div>'
            f'<div class="vp-gpu-row">{badges}</div></div>'
        )
    return (
        '<figure class="viz-plate"><figcaption class="vp-head"><div class="vp-head-top">'
        '<span class="vp-fig">Figure 3.1</span>'
        '<span class="vp-title">Transformer Memory (VRAM) Breakdown</span>'
        '<span class="vp-meta">7B parameters · 8K context · B = 1</span></div>'
        '<span class="vp-sub">Contrasting full mixed-precision AdamW training against bf16 and int4 inference with 4:1 GQA KV cache. Training is dominated by fp32 optimizer states (12 bytes/param).</span>'
        f'</figcaption><div class="vp-body vp-vram-list">{"".join(blocks)}</div></figure>'
    )


def render_viz_roofline() -> str:
    x0, x1, y0, y1 = 62.0, 616.0, 200.0, 22.0
    lx = lambda v: x0 + (math.log10(max(0.8, v)) - math.log10(0.8)) / (math.log10(2048) - math.log10(0.8)) * (x1 - x0)
    ly = lambda v: y0 - (math.log10(max(1.0, v)) - math.log10(1.0)) / (math.log10(2000) - math.log10(1.0)) * (y0 - y1)
    svg = []
    for t in [1, 4, 16, 64, 256, 1024]:
        x = lx(t)
        svg.append(f'<line x1="{x:.1f}" y1="{y1}" x2="{x:.1f}" y2="{y0}" stroke="#e8e4df" stroke-width="0.9" stroke-dasharray="3 5"/>')
        svg.append(f'<text x="{x:.1f}" y="{y0 + 15:.1f}" text-anchor="middle" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="10">{t}</text>')
    for t in [1, 10, 100, 1000]:
        y = ly(t)
        svg.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e8e4df" stroke-width="0.9" stroke-dasharray="3 5"/>')
        svg.append(f'<text x="{x0 - 8:.1f}" y="{y + 3.5:.1f}" text-anchor="end" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="10">{t}</text>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#ccc5be" stroke-width="1"/>')
    svg.append(f'<line x1="{x0}" y1="{y1}" x2="{x0}" y2="{y0}" stroke="#ccc5be" stroke-width="1"/>')
    for name, peak, bw, col, sw, dash in [
        ("H100 SXM · 989 TFLOP/s · 3.35 TB/s", 989.0, 3.35, "#20201e", "1.9", ""),
        ("RTX 4090 · 165 TFLOP/s · 1.00 TB/s", 165.0, 1.00, "#806047", "1.5", ' stroke-dasharray="5 3"'),
    ]:
        ridge = peak / bw
        rx, ry = lx(ridge), ly(peak)
        sx0, sy0 = (lx(1.0 / bw), y0) if 0.8 * bw < 1.0 else (x0, ly(0.8 * bw))
        svg.append(f'<polyline points="{sx0:.1f},{sy0:.1f} {rx:.1f},{ry:.1f} {x1:.1f},{ry:.1f}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}/>')
        svg.append(f'<line x1="{rx:.1f}" y1="{ry:.1f}" x2="{rx:.1f}" y2="{y0:.1f}" stroke="{col}" stroke-opacity="0.32" stroke-dasharray="2 3" stroke-width="0.9"/>')
        lbl_y = ry - 7 if peak > 500 else ry + 13
        svg.append(f'<text x="{x1 - 4:.1f}" y="{lbl_y:.1f}" text-anchor="end" fill="{col}" stroke="#ffffff" stroke-width="3.5" paint-order="stroke" stroke-linejoin="round" font-family="Inter,Segoe UI,sans-serif" font-size="9.6" font-weight="500">{name}</text>')
    for ai, perf, col, lbl, anchor, dx, dy in [
        (1, 3.35, "#b85d3b", "Decode B=1 · 3.35 TFLOP/s (0.34% util)", "start", 10, 14),
        (32, 107.2, "#b07312", "Batched decode B=32 · 107 TFLOP/s", "end", -9, -8),
        (512, 989.0, "#4f8c1f", "Prefill B=512 · 989 TFLOP/s (compute-bound)", "end", 56, 17),
    ]:
        px, py = lx(ai), ly(perf)
        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.6"/>')
        svg.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" fill="{col}" stroke="#ffffff" stroke-width="4" paint-order="stroke" stroke-linejoin="round" font-family="Inter,Segoe UI,sans-serif" font-size="9.4" font-weight="500">{lbl}</text>')
    svg.append(f'<text x="{lx(165.0) - 4:.1f}" y="{y0 - 6:.1f}" text-anchor="end" fill="#806047" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.0">I*≈165</text>')
    svg.append(f'<text x="{lx(989.0 / 3.35) + 4:.1f}" y="{y0 - 6:.1f}" text-anchor="start" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.0">I*≈295</text>')
    svg.append(f'<text x="{(x0 + x1) / 2:.1f}" y="234" text-anchor="middle" fill="#625d57" font-family="Inter,Segoe UI,sans-serif" font-size="10.5">Arithmetic Intensity (FLOP/Byte ≈ tokens per weight load B, log scale)</text>')
    svg.append(f'<text x="16" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" fill="#625d57" font-family="Inter,Segoe UI,sans-serif" font-size="10.5" transform="rotate(-90 16 {(y0 + y1) / 2:.1f})">Attainable TFLOP/s (log)</text>')
    return (
        '<figure class="viz-plate"><figcaption class="vp-head"><div class="vp-head-top">'
        '<span class="vp-fig">Figure 4.1</span>'
        '<span class="vp-title">Roofline Model: Memory Bandwidth Wall vs. Peak Compute</span>'
        '<span class="vp-meta">bf16 linear layer · log-log</span></div>'
        '<span class="vp-sub">Single-request decode (B = 1) sits deep on the memory-bandwidth slope; batching past the hardware ridge point I* enters the compute-bound ceiling.</span>'
        f'</figcaption><div class="vp-body"><svg class="vp-svg" viewBox="0 0 640 244" xmlns="http://www.w3.org/2000/svg">{"".join(svg)}</svg></div></figure>'
    )


def render_viz_ssm() -> str:
    a, D = -1.0, 0.50
    abar = math.exp(a * D)
    bbar = (abar - 1.0) / a
    half = math.log(2) / (-a * D)
    x0, x1, y0, y1, tmax = 34.0, 290.0, 144.0, 16.0, 2.2
    sx = lambda t: x0 + (t / tmax) * (x1 - x0)
    sy = lambda y: y0 - y * (y0 - y1)
    curve = [f"{sx(i / 60 * tmax):.1f},{sy(math.exp(a * i / 60 * tmax)):.1f}" for i in range(61)]
    shade = [f"{sx(0):.1f},{y0:.1f}"] + [f"{sx(i / 36 * D):.1f},{sy(math.exp(a * i / 36 * D)):.1f}" for i in range(37)] + [f"{sx(D):.1f},{y0:.1f}"]
    svg1 = (
        f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#ccc5be" stroke-width="1"/>'
        f'<line x1="{x0}" y1="{y1}" x2="{x0}" y2="{y0}" stroke="#ccc5be" stroke-width="1"/>'
        f'<line x1="{x0}" y1="{sy(0.5):.1f}" x2="{x1}" y2="{sy(0.5):.1f}" stroke="#e8e4df" stroke-width="0.8" stroke-dasharray="3 5"/>'
        f'<polygon points="{" ".join(shade)}" fill="#4f8c1f" fill-opacity="0.18"/>'
        f'<polyline points="{" ".join(curve)}" fill="none" stroke="#20201e" stroke-width="1.6"/>'
        f'<line x1="{sx(D):.1f}" y1="{sy(abar):.1f}" x2="{sx(D):.1f}" y2="{y0:.1f}" stroke="#4f8c1f" stroke-width="1.3" stroke-dasharray="3 2"/>'
        f'<circle cx="{sx(D):.1f}" cy="{sy(abar):.1f}" r="3.4" fill="#4f8c1f"/>'
        f'<text x="{x0 - 6}" y="{y1 + 4}" text-anchor="end" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.2">1</text>'
        f'<text x="{x0 - 6}" y="{sy(0.5) + 3.2:.1f}" text-anchor="end" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.2">0.5</text>'
        f'<text x="{x0 - 6}" y="{y0 + 3}" text-anchor="end" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.2">0</text>'
        f'<text x="{sx(0):.1f}" y="{y0 + 14}" text-anchor="middle" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9">0</text>'
        f'<text x="{sx(D):.1f}" y="{y0 + 14}" text-anchor="middle" fill="#4f8c1f" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.2" font-weight="500">Δ=0.50</text>'
        f'<text x="{sx(1.0):.1f}" y="{y0 + 14}" text-anchor="middle" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9">1.0</text>'
        f'<text x="{sx(2.0):.1f}" y="{y0 + 14}" text-anchor="middle" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9">2.0</text>'
        f'<text x="{x1 + 3:.1f}" y="{y0 + 3:.1f}" text-anchor="start" fill="#625d57" font-family="Inter,Segoe UI,sans-serif" font-size="9.2" font-style="italic">τ</text>'
        f'<text x="{sx(1.35):.1f}" y="{sy(math.exp(-1.35)) - 8:.1f}" fill="#625d57" font-family="Inter,Segoe UI,sans-serif" font-size="9.5">e<tspan baseline-shift="super" font-size="72%">aτ</tspan></text>'
        f'<text x="46.5" y="103.0" text-anchor="start" fill="#4f8c1f" font-family="IBM Plex Mono,Consolas,monospace" font-size="9" font-weight="500">b={bbar:.2f}</text>'
        f'<line x1="46.6" y1="94.8" x2="51.8" y2="94.8" stroke="#4f8c1f" stroke-width="0.9"/>'
    )
    N, ymax = 10, 0.80
    series = [("Δ=0.25 · retain", 0.25, "#2d7a5b"), ("Δ=0.50 · balanced", 0.50, "#806047"), ("Δ=1.20 · overwrite", 1.20, "#b85d3b")]
    svg2 = [
        f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#ccc5be" stroke-width="1"/>',
        f'<line x1="{x0}" y1="{y1}" x2="{x0}" y2="{y0}" stroke="#ccc5be" stroke-width="1"/>',
        f'<line x1="{x0}" y1="{(y0+y1)/2:.1f}" x2="{x1}" y2="{(y0+y1)/2:.1f}" stroke="#e8e4df" stroke-width="0.8" stroke-dasharray="3 5"/>',
        f'<text x="{x0 - 6}" y="{y1 + 4}" text-anchor="end" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.2">0.8</text>',
        f'<text x="{x0 - 6}" y="{(y0+y1)/2 + 3.2:.1f}" text-anchor="end" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.2">0.4</text>',
        f'<text x="{x0 - 6}" y="{y0 + 3}" text-anchor="end" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.2">0</text>',
        f'<text x="{x1 + 3:.1f}" y="{y0 + 14:.1f}" text-anchor="start" fill="#625d57" font-family="Inter,Segoe UI,sans-serif" font-size="9.2" font-style="italic">k</text>',
    ]
    step_w = (x1 - x0 - 14) / (N - 1)
    for k in range(N):
        svg2.append(f'<text x="{x0 + 7 + k * step_w:.1f}" y="{y0 + 14}" text-anchor="middle" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9">{k}</text>')
    for idx, (lbl, d_val, col) in enumerate(series):
        ab = math.exp(a * d_val)
        bb = (ab - 1.0) / a
        vals = [ab ** k * bb for k in range(N)]
        pts = [f"{x0 + 7 + k * step_w:.1f},{y0 - (v / ymax) * (y0 - y1):.1f}" for k, v in enumerate(vals)]
        svg2.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="1.6"/>')
        for k, v in enumerate(vals):
            svg2.append(f'<circle cx="{x0 + 7 + k * step_w:.1f}" cy="{y0 - (v / ymax) * (y0 - y1):.1f}" r="2.3" fill="{col}"/>')
        ly_leg = y1 + 10 + idx * 14
        svg2.append(f'<line x1="168" y1="{ly_leg - 3}" x2="182" y2="{ly_leg - 3}" stroke="{col}" stroke-width="1.8"/>')
        svg2.append(f'<text x="187" y="{ly_leg}" fill="{col}" font-family="Inter,Segoe UI,sans-serif" font-size="9.2" font-weight="500">{lbl}</text>')
    return (
        '<figure class="viz-plate"><figcaption class="vp-head"><div class="vp-head-top">'
        '<span class="vp-fig">Figure 11.1</span>'
        '<span class="vp-title">SSM Zero-Order Hold &amp; Selective Memory Decay</span>'
        f'<span class="vp-meta">a = −1 · b = 1 · Δ = 0.50 · \\(\\bar{{a}}\\) = {abar:.3f} · t½ ≈ {half:.1f}</span></div>'
        f'<span class="vp-sub">Shaded integral \\(\\bar{{b}} = \\int_0^\\Delta e^{{a\\tau}}\\,d\\tau = {bbar:.3f}\\). Larger \\(\\Delta\\) writes new tokens aggressively; smaller \\(\\Delta\\) preserves long-range hidden state.</span>'
        '</figcaption><div class="vp-body vp-grid-2">'
        f'<div class="vp-col"><div class="vp-col-head">Continuous Kernel e<sup>aτ</sup> &amp; Integral [0, Δ]</div><svg class="vp-svg" viewBox="0 0 304 164" xmlns="http://www.w3.org/2000/svg">{svg1}</svg></div>'
        f'<div class="vp-col"><div class="vp-col-head">Discrete Impulse Response \\(\\bar{{a}}^k \\cdot \\bar{{b}}\\) (by Step \\(\\Delta\\))</div><svg class="vp-svg" viewBox="0 0 304 164" xmlns="http://www.w3.org/2000/svg">{"".join(svg2)}</svg></div>'
        '</div></figure>'
    )


VIZ_RENDERERS = {
    "softmax": render_viz_softmax,
    "attention": render_viz_attention,
    "vram": render_viz_vram,
    "roofline": render_viz_roofline,
    "ssm": render_viz_ssm,
}


def parse_chapter(num: int) -> ChapterInfo:
    path = CHAPTERS_DIR / f"ch{num:02d}.md"
    raw = path.read_text(encoding="utf-8").strip()
    word_count = len(re.findall(r"\b\w+\b", raw))
    lines = raw.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError(f"{path} missing leading H1 chapter heading.")

    full_heading = lines[0][2:].strip()
    title = re.sub(r"^(?:Chapter\s+\d+|Prologue|Field Guide)\s*:\s*", "", full_heading, flags=re.I).strip()
    body_md = "\n".join(lines[1:]).strip()

    # Protect display $$...$$ and \[...\] + inline \(...\) from Python-Markdown escaping backslashes.
    math_slots: list[str] = []

    def _stash_math(m: re.Match[str]) -> str:
        idx = len(math_slots)
        math_slots.append(m.group(0))
        return f"MATHSLOTTOKEN{idx}END"

    body_md = re.sub(r"\$\$[\s\S]*?\$\$", _stash_math, body_md)
    body_md = re.sub(r"\\\[[\s\S]*?\\\]", _stash_math, body_md)
    body_md = re.sub(r"\\\([\s\S]*?\\\)", _stash_math, body_md)

    sections: list[SectionInfo] = []
    sec_counter = 0
    processed_lines: list[str] = []
    for line in body_md.splitlines():
        if line.startswith("## "):
            sec_counter += 1
            sec_title = line[3:].strip()
            sec_id = f"ch-{num:02d}-s-{sec_counter}"
            title_html = render_inline_md(sec_title)
            sections.append(SectionInfo(id=sec_id, title=sec_title, title_html=title_html))
            processed_lines.append(f'<h3 id="{sec_id}">{title_html}</h3>')
        else:
            processed_lines.append(line)

    body_html = markdown.markdown(
        "\n".join(processed_lines),
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html",
    )

    # Expand <!-- FIG:name --> figure plate markers into crisp OG SVG plates.
    def _replace_fig(m: re.Match[str]) -> str:
        key = m.group(1).strip().lower()
        fn = VIZ_RENDERERS.get(key)
        return fn() if fn else m.group(0)

    body_html = re.sub(r"(?:<p>)?\s*<!--\s*FIG:([a-z0-9_-]+)\s*-->\s*(?:</p>)?", _replace_fig, body_html, flags=re.I)

    # Upgrade Markdown blockquotes & tables into exact OG Paper Edition components
    # BEFORE restoring raw LaTeX so BeautifulSoup never misparses `<t` or `i<j` as HTML tags.
    soup = BeautifulSoup(body_html, "html.parser")
    for tbl in soup.find_all("table"):
        cls = tbl.get("class") or []
        if "tbl" not in cls and "vp-mat" not in cls:
            tbl["class"] = cls + ["tbl"]

    for bq in list(soup.find_all("blockquote")):
        first_p = bq.find("p")
        badge = "Sidebar"
        heading_text = ""
        if first_p:
            strong = first_p.find("strong")
            raw_p = first_p.get_text(strip=True)
            if strong and raw_p == strong.get_text(strip=True):
                raw_h = strong.get_text(strip=True)
                m = re.match(
                    r"^(Sidebar|Optional|Grab a pen|Engineering note|Math check|Warning|Definition|Note|Plain English|Symbol decoder|How to read it|Intuition|Dossier|Case file|Incident|Field note|Timeline)\s*[:·-]\s*(.*)$",
                    raw_h,
                    re.I,
                )
                if m:
                    badge = m.group(1).strip()
                    heading_text = m.group(2).strip()
                else:
                    heading_text = raw_h
                first_p.decompose()

        b_key = badge.lower()
        if b_key in ("engineering note", "math check", "warning", "definition", "plain english", "symbol decoder", "how to read it", "intuition", "incident", "case file"):
            cls_map = {
                "engineering note": "blk blk-tip",
                "math check": "blk blk-m",
                "plain english": "blk blk-m",
                "symbol decoder": "blk blk-m",
                "how to read it": "blk blk-m",
                "intuition": "blk blk-tip",
                "warning": "blk blk-warn",
                "incident": "blk blk-warn",
                "case file": "blk blk-warn",
                "definition": "blk blk-def",
            }
            box = soup.new_tag("div", **{"class": cls_map[b_key]})
            h4 = soup.new_tag("h4")
            h4.string = f"{badge}: {heading_text}" if heading_text else badge
            box.append(h4)
            for child in list(bq.contents):
                box.append(child.extract())
            bq.replace_with(box)
        else:
            extra_cls = " blk-pen" if b_key == "grab a pen" else ""
            dd = soup.new_tag("div", **{"class": f"deep-dive{extra_cls}"})
            head = soup.new_tag("div", **{"class": "dd-head"})
            b_span = soup.new_tag("span", **{"class": "dd-badge"})
            b_span.string = badge.upper()
            head.append(b_span)
            if heading_text:
                t_span = soup.new_tag("span", **{"class": "dd-title"})
                t_span.string = heading_text
                head.append(t_span)
            dd.append(head)
            dd_body = soup.new_tag("div", **{"class": "dd-body"})
            for child in list(bq.contents):
                dd_body.append(child.extract())
            dd.append(dd_body)
            bq.replace_with(dd)

    final_html = str(soup)

    # Restore raw math expressions AFTER BeautifulSoup so `<` inside LaTeX stays intact for KaTeX.
    for idx, expr in enumerate(math_slots):
        token = f"MATHSLOTTOKEN{idx}END"
        if expr.startswith("$$") or expr.startswith(r"\["):
            final_html = final_html.replace(f"<p>{token}</p>", expr)
        final_html = final_html.replace(token, expr)

    return ChapterInfo(
        id=f"ch-{num:02d}",
        number=num,
        num_str="00" if num == 0 else f"{num:02d}",
        label="Field Guide" if num == 0 else f"Chapter {num:02d}",
        part=1 if num <= 12 else 2,
        title=title,
        word_count=word_count,
        body_html=final_html,
        sections=sections,
    )


def build_css(fonts_uri: str) -> str:
    return f"""
@font-face {{
  font-family: "Inter";
  font-style: normal;
  font-weight: 100 900;
  src: url("{fonts_uri}/inter-latin-wght-normal.woff2") format("woff2");
  unicode-range: U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD;
}}
@font-face {{
  font-family: "Inter";
  font-style: normal;
  font-weight: 100 900;
  src: url("{fonts_uri}/inter-latin-ext-wght-normal.woff2") format("woff2");
  unicode-range: U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF;
}}

@page {{
  size: 210mm 280mm;
  margin: 17mm 11mm 17mm 11mm;
}}
@page cover {{
  size: 210mm 280mm;
  margin: 0;
}}
@page part {{
  size: 210mm 280mm;
  margin: 17mm 11mm 17mm 11mm;
}}

/* Exact CFX Paper Edition tokens calibrated for physical 16-level e-ink & white paper */
:root {{
  --bg: #ffffff;
  --surface: #e3e0da;
  --hover: #d8d4cd;
  --line: #c4bfb7;
  --line-2: #969087;
  --fg: #141412;
  --fg-2: #3d3935;
  --fg-3: #524d47;
  --accent: #664932;
  --accent-soft: #e4ded7;

  --series-green: #386914;
  --positive: #1f5c43;
  --positive-soft: #dde5e0;
  --warning: #8a5708;
  --warning-soft: #e7e1d4;
  --rust: #944428;
  --rust-soft: #e8ded9;
  --math: #433c54;
  --math-soft: #e2e0e8;
  --def: #1e3a57;
  --def-soft: #dce2e9;

  --font-sans: "DM Sans", "Inter", "Segoe UI", "Microsoft YaHei UI", "Noto Sans SC", "Segoe UI Emoji", -apple-system, sans-serif;
  --font-mono: "IBM Plex Mono", "Cascadia Mono", Consolas, ui-monospace, monospace;
}}

*, *::before, *::after {{ box-sizing: border-box; }}

html, body {{
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--fg);
  font-family: var(--font-sans);
  font-size: 11pt;
  line-height: 1.56;
  font-synthesis: none;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}}

p, li {{
  orphans: 3;
  widows: 3;
  text-align: left;
  overflow-wrap: break-word;
  word-break: normal;
}}

a {{ color: inherit; text-decoration: none; }}

h1, h2, h3, h4, h5 {{
  font-family: var(--font-sans);
  font-weight: 550;
  color: var(--fg);
  break-after: avoid;
  page-break-after: avoid;
  margin: 0;
}}

code, pre, .mono {{ font-family: var(--font-mono); }}

/* ================= COVER PAGE (Ultra-Minimal Pure White Monograph) ================= */
.cover-page {{
  page: cover;
  width: 210mm;
  height: 280mm;
  background: #ffffff;
  color: var(--fg);
  display: flex;
  flex-direction: column;
  padding: 28mm 14mm 22mm 14mm;
  overflow: hidden;
  break-after: page;
}}
.cover-accent-rule {{
  width: 24mm;
  height: 2px;
  background: var(--accent);
  margin-bottom: 8mm;
}}
.cover-title {{
  margin: 0;
  font-size: 52pt;
  font-weight: 500;
  line-height: 1.02;
  letter-spacing: -2.4px;
  color: var(--fg);
}}
.cover-title .amp {{
  color: var(--accent);
  font-weight: 400;
}}
.cover-art-wrap {{
  margin-top: auto;
  margin-bottom: 18mm;
}}
.cover-mark {{
  font-family: var(--font-mono);
  font-size: 8.5pt;
  letter-spacing: 0.14em;
  color: var(--fg-3);
}}

/* ================= TABLE OF CONTENTS (Sleek Hairline Index) ================= */
.toc-page {{ break-before: page; }}
.fm-head {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  padding-bottom: 3.5mm;
  border-bottom: 1px solid var(--line);
  margin-bottom: 5.5mm;
}}
.fm-title {{
  font-size: 18pt;
  font-weight: 550;
  letter-spacing: -0.6px;
  color: var(--fg);
}}
.toc-part {{
  margin: 4mm 0 2mm;
}}
.toc-part-head {{
  display: flex;
  align-items: baseline;
  gap: 7pt;
  padding: 1.8mm 0 1.4mm;
  border-bottom: 1px solid var(--line-2);
  font-size: 8.8pt;
  color: var(--fg);
  break-after: avoid;
}}
.toc-part-head .tp-code {{
  font-family: var(--font-mono);
  font-size: 7.8pt;
  font-weight: 500;
  color: var(--accent);
}}
.toc-part-head .tp-title {{
  font-weight: 550;
  letter-spacing: -0.2px;
  color: var(--fg);
}}
.toc-part-head .tp-pg {{
  margin-left: auto;
  font-family: var(--font-mono);
  font-size: 8pt;
  color: var(--fg-3);
  font-variant-numeric: tabular-nums;
}}
.toc-row {{
  display: flex;
  align-items: baseline;
  gap: 6pt;
  padding: 1.55mm 0;
  border-bottom: 1px solid var(--line);
  font-size: 8.9pt;
  color: var(--fg);
  break-inside: avoid;
}}
.toc-num {{
  width: 22pt;
  flex: none;
  font-family: var(--font-mono);
  font-size: 8pt;
  font-weight: 500;
  color: var(--accent);
  font-variant-numeric: tabular-nums;
}}
.toc-name {{ font-weight: 450; color: var(--fg); }}
.toc-dots {{ flex: 1; min-width: 8pt; }}
.toc-pg {{
  flex: none;
  font-family: var(--font-mono);
  font-size: 8.3pt;
  font-weight: 500;
  color: var(--fg);
  min-width: 20pt;
  text-align: right;
  font-variant-numeric: tabular-nums;
}}

/* ================= PART DIVIDER (Airy Pure White) ================= */
.part-divider {{
  page: part;
  break-before: page;
  break-after: page;
  min-height: 242mm;
  display: flex;
  flex-direction: column;
  justify-content: center;
  padding: 0 2mm;
}}
.pd-kicker {{
  display: inline-block;
  align-self: flex-start;
  font-family: var(--font-mono);
  font-size: 8.8pt;
  font-weight: 500;
  color: var(--accent);
  padding-bottom: 2.5pt;
  border-bottom: 2px solid var(--accent);
  margin-bottom: 5mm;
}}
.pd-title {{
  font-size: 28pt;
  font-weight: 500;
  line-height: 1.1;
  letter-spacing: -1px;
  color: var(--fg);
  margin: 0 0 8mm;
}}
.pd-list {{
  list-style: none;
  margin: 0;
  padding: 0;
  border-top: 1px solid var(--line-2);
}}
.pd-list li {{
  display: flex;
  align-items: baseline;
  gap: 10pt;
  padding: 2.4mm 0;
  border-bottom: 1px solid var(--line);
  font-size: 9.2pt;
}}
.pd-list .pdl-num {{
  width: 24pt;
  font-family: var(--font-mono);
  font-weight: 500;
  color: var(--accent);
  font-size: 8.4pt;
  flex: none;
}}
.pd-list .pdl-ttl {{
  font-weight: 500;
  color: var(--fg);
  flex: 1;
}}

/* ================= CHAPTER ================= */
.chapter {{ break-before: page; }}
.ch-head {{
  padding-bottom: 4mm;
  border-bottom: 1px solid var(--line-2);
  margin-bottom: 4.5mm;
}}
.ch-kicker {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8pt;
  margin-bottom: 2.8mm;
}}
.ch-num-tab {{
  font-family: var(--font-mono);
  font-size: 8pt;
  font-weight: 500;
  color: var(--fg);
  padding-bottom: 2pt;
  border-bottom: 2px solid var(--accent);
}}
.ch-part-tag {{
  font-family: var(--font-mono);
  font-size: 7.6pt;
  color: var(--fg-3);
}}
.ch-head h2 {{
  font-size: 23pt;
  font-weight: 550;
  line-height: 1.14;
  letter-spacing: -0.8px;
  color: var(--fg);
  margin: 0;
}}

/* Borderless hairline chapter outline */
.ch-outline {{
  margin: 0 0 5.5mm;
  padding: 2.8mm 0 3.2mm;
  border-bottom: 1px solid var(--line);
  break-inside: avoid;
}}
.ch-outline ul {{
  margin: 0;
  padding-left: 0;
  list-style: none;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1.5mm 16pt;
  font-size: 8.8pt;
  line-height: 1.42;
  color: var(--fg-2);
}}
.ch-outline li {{ margin: 0; }}

/* Body prose */
.ch-body h3 {{
  font-size: 14pt;
  font-weight: 550;
  line-height: 1.26;
  letter-spacing: -0.4px;
  color: var(--fg);
  margin: 8mm 0 3mm;
  padding-top: 3.8mm;
  border-top: 1px solid var(--line);
  break-after: avoid;
  page-break-after: avoid;
}}
.ch-body > h3:first-child {{ margin-top: 2mm; padding-top: 0; border-top: 0; }}
.ch-body h4 {{
  font-size: 11.4pt;
  font-weight: 600;
  margin: 5mm 0 2mm;
  color: var(--fg);
  break-after: avoid;
  page-break-after: avoid;
}}
.ch-body p {{
  margin: 2.7mm 0;
  font-size: 11pt;
  line-height: 1.58;
  color: var(--fg);
}}
.ch-body ul, .ch-body ol {{ margin: 2.4mm 0; padding-left: 16pt; }}
.ch-body li {{
  font-size: 10.8pt;
  line-height: 1.54;
  margin: 1.3mm 0;
  color: var(--fg);
}}
.ch-body li::marker {{ color: var(--fg-3); }}
.ch-body strong {{ font-weight: 600; color: var(--fg); }}
.ch-body em {{ font-style: italic; color: var(--fg-2); }}
.ch-body hr {{ border: 0; border-top: 1px solid var(--line); margin: 5.5mm 0; }}

/* Callout blocks (.blk) & Deep-dive sidebars (.deep-dive) */
.blk {{
  margin: 4.2mm 0;
  padding: 2.8mm 3.8mm 3mm 4mm;
  background: var(--surface);
  border: 0.6pt solid var(--line);
  border-left: 2.5px solid var(--line-2);
  orphans: 3;
  widows: 3;
}}
.blk > h4 {{
  margin: 0 0 1.8mm !important;
  font-size: 9.8pt !important;
  font-weight: 600;
  color: var(--fg);
  break-after: avoid;
}}
.blk p {{ font-size: 10.3pt; line-height: 1.55; margin: 1.8mm 0; color: var(--fg); orphans: 3; widows: 3; }}
.blk li {{ orphans: 3; widows: 3; }}
.blk-tip {{ border-left-color: var(--positive); background: var(--positive-soft); }}
.blk-tip > h4 {{ color: var(--positive); }}
.blk-q {{ border-left-color: var(--warning); background: var(--warning-soft); }}
.blk-q > h4 {{ color: var(--warning); }}
.blk-m {{ border-left-color: var(--math); background: var(--math-soft); }}
.blk-m > h4 {{ color: var(--math); }}
.blk-warn {{ border-left-color: var(--rust); background: var(--rust-soft); }}
.blk-warn > h4 {{ color: var(--rust); }}

.deep-dive {{
  margin: 4.5mm 0;
  padding: 2.6mm 0 2.8mm 4mm;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  border-left: 2px solid var(--accent);
  background: #ffffff;
  orphans: 3;
  widows: 3;
}}
.dd-head {{
  display: flex;
  align-items: baseline;
  gap: 7pt;
  margin-bottom: 1.8mm;
  break-after: avoid;
}}
.dd-badge {{
  font-family: var(--font-mono);
  font-size: 6.9pt;
  font-weight: 500;
  color: var(--accent);
  letter-spacing: 0.04em;
  text-transform: uppercase;
  flex: none;
}}
.dd-title {{
  font-size: 10.2pt;
  font-weight: 600;
  color: var(--fg);
}}
.dd-body p {{ font-size: 10.2pt; line-height: 1.54; margin: 1.6mm 0; color: var(--fg-2); orphans: 3; widows: 3; }}
.dd-body li {{ font-size: 10pt; line-height: 1.5; color: var(--fg-2); orphans: 3; widows: 3; }}
.dd-body > :first-child {{ margin-top: 0; }}
.dd-body > :last-child {{ margin-bottom: 0; }}

.keep-together {{ break-inside: avoid; page-break-inside: avoid; }}
.k-keep {{ white-space: nowrap; }}

/* Code & inline terms */
pre {{
  background: var(--surface);
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  padding: 2.8mm 3.4mm;
  font-size: 7.3pt;
  line-height: 1.48;
  margin: 3.5mm 0;
  white-space: pre-wrap;
  overflow-wrap: break-word;
}}
pre code {{ background: none; padding: 0; font-size: inherit; }}
code {{
  font-size: 9.2pt;
  background: var(--surface);
  padding: 0.5pt 1.6pt;
  color: var(--fg);
}}
.blk code {{ background: #ffffff; border: 0.4pt solid var(--line); }}

/* Math (KaTeX) */
.katex {{ font-size: 1.03em; break-inside: avoid; page-break-inside: avoid; }}
.katex-block-wrap {{
  margin: 3.5mm 0;
  padding-bottom: 1.5mm;
  text-align: center;
  overflow: visible;
  break-inside: avoid;
}}
.katex-display {{ margin: 0 !important; overflow: visible !important; }}
.katex-display > .katex {{ font-size: 1.01em; white-space: normal; }}

/* Hairline tables */
.tbl {{
  width: 100%;
  border-collapse: collapse;
  margin: 4.5mm 0;
  font-size: 9.3pt;
  line-height: 1.44;
  font-variant-numeric: tabular-nums;
}}
.tbl thead {{ display: table-header-group; }}
.tbl tr {{ break-inside: avoid; page-break-inside: avoid; }}
.tbl th, .tbl td {{
  padding: 2.1mm 2.5mm;
  text-align: left;
  vertical-align: top;
  border-bottom: 1px solid var(--line);
  overflow-wrap: break-word;
}}
.tbl thead th {{
  border-top: 1px solid var(--line-2);
  border-bottom: 1px solid var(--line-2);
  font-size: 8.2pt;
  font-weight: 500;
  color: var(--fg-3);
  background: #ffffff;
}}
.tbl tbody tr:last-child td {{ border-bottom: 1px solid var(--line-2); }}
.tbl td code {{ font-size: 8pt; }}

/* Definition callout (.blk-def) */
.blk-def {{
  border-top: 1px solid var(--line-2);
  border-bottom: 1px solid var(--line-2);
  border-left: 2.5px solid var(--def);
  background: var(--def-soft);
}}
.blk-def > h4 {{
  color: var(--def);
  font-family: var(--font-mono);
  font-size: 8.2pt !important;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}}
.blk-pen {{ border-left-color: var(--warning); }}
.blk-pen .dd-badge {{ color: var(--warning); }}

/* ================= SLEEK FIGURE PLATES (.viz-plate) ================= */
.viz-plate {{
  margin: 5mm 0;
  padding: 3.5mm 0 3.8mm;
  border-top: 1px solid var(--line-2);
  border-bottom: 1px solid var(--line-2);
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
}}
.vp-head {{
  padding-bottom: 2.5mm;
  border-bottom: 1px solid var(--line);
  margin-bottom: 3mm;
}}
.vp-head-top {{
  display: flex;
  align-items: baseline;
  gap: 7pt;
}}
.vp-fig {{
  font-family: var(--font-mono);
  font-size: 7.5pt;
  font-weight: 500;
  color: var(--accent);
  white-space: nowrap;
  flex: none;
}}
.vp-title {{
  font-size: 9.4pt;
  font-weight: 550;
  letter-spacing: -0.2px;
  color: var(--fg);
}}
.vp-meta {{
  margin-left: auto;
  font-family: var(--font-mono);
  font-size: 7.4pt;
  color: var(--fg-3);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  flex: none;
}}
.vp-sub {{
  display: block;
  font-size: 7.8pt;
  color: var(--fg-3);
  margin-top: 1.2mm;
  line-height: 1.44;
}}
.vp-body {{ padding: 0; }}
.vp-grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 5mm; }}
.vp-grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6mm; }}
.vp-col-head {{
  font-family: var(--font-mono);
  font-size: 7.6pt;
  font-weight: 500;
  color: var(--fg);
  margin-bottom: 2.4mm;
  padding-bottom: 1.2mm;
  border-bottom: 1px solid var(--line);
}}
.vp-bars {{ display: flex; flex-direction: column; gap: 2.2mm; }}
.vp-bar-row {{
  display: grid;
  grid-template-columns: 38pt 1fr 27pt;
  align-items: center;
  gap: 5pt;
  font-size: 7.5pt;
  font-variant-numeric: tabular-nums;
}}
.vp-tok {{ font-family: var(--font-mono); color: var(--fg); font-weight: 500; }}
.vp-track {{ height: 3pt; background: var(--line); overflow: hidden; }}
.vp-fill {{ height: 100%; background: var(--series-green); }}
.vp-bar-row.cut .vp-fill {{ background: var(--line-2); }}
.vp-bar-row.cut .vp-tok, .vp-bar-row.cut .vp-pct {{ color: var(--fg-3); }}
.vp-pct {{ font-family: var(--font-mono); font-size: 7.2pt; text-align: right; color: var(--fg); }}
.vp-mini-stats {{
  margin-top: 2.6mm;
  padding-top: 1.8mm;
  border-top: 1px solid var(--line);
  display: flex;
  justify-content: space-between;
  font-family: var(--font-mono);
  font-size: 7pt;
  color: var(--fg-3);
  font-variant-numeric: tabular-nums;
}}
.vp-mini-stats b {{ color: var(--fg); font-weight: 500; }}
.vp-mat {{
  width: 100%;
  border-collapse: collapse;
  font-family: var(--font-mono);
  font-size: 7.6pt;
  font-variant-numeric: tabular-nums;
}}
.vp-mat th {{ font-weight: 500; color: var(--fg-3); padding: 2pt 3pt; text-align: center; font-size: 7.1pt; }}
.vp-mat th.vp-rq {{ text-align: right; padding-right: 5pt; color: var(--fg-2); }}
.vp-mat td {{ text-align: center; padding: 3.5pt 2pt; border: 1px solid var(--line); }}
.vp-mat td.vp-masked {{
  color: var(--fg-3);
  background: repeating-linear-gradient(-45deg, transparent, transparent 2.5pt, var(--surface) 2.5pt, var(--surface) 5pt);
}}
.vp-mat tr.vp-row-hi td {{ border-color: var(--line-2); }}
.vp-mat tr.vp-row-hi th.vp-rq {{ color: var(--accent); font-weight: 600; }}
.vp-cap {{ font-size: 7.6pt !important; color: var(--fg-2) !important; margin: 2.2mm 0 0 !important; line-height: 1.44 !important; }}
.vp-vram-list {{ display: flex; flex-direction: column; gap: 3.8mm; }}
.vp-vram-row {{ padding-bottom: 3mm; border-bottom: 1px solid var(--line); }}
.vp-vram-row:last-child {{ padding-bottom: 0; border-bottom: 0; }}
.vp-vram-top {{ display: flex; justify-content: space-between; align-items: baseline; font-size: 8.2pt; margin-bottom: 1.8mm; }}
.vp-vram-lbl {{ font-weight: 550; color: var(--fg); }}
.vp-vram-tot {{ font-family: var(--font-mono); font-weight: 500; color: var(--fg); font-variant-numeric: tabular-nums; }}
.vp-stack {{ display: flex; height: 5.5pt; width: 100%; background: var(--line); gap: 1px; overflow: hidden; }}
.vp-seg {{ height: 100%; }}
.vp-leg-row {{ display: flex; flex-wrap: wrap; gap: 2pt 12pt; margin-top: 1.8mm; font-size: 7.4pt; color: var(--fg-2); font-variant-numeric: tabular-nums; }}
.vp-leg {{ display: inline-flex; align-items: center; gap: 4pt; }}
.vp-leg i {{ width: 5.5pt; height: 5.5pt; border-radius: 50%; display: inline-block; }}
.vp-leg b {{ font-family: var(--font-mono); font-weight: 500; color: var(--fg); }}
.vp-gpu-row {{ display: flex; gap: 14pt; margin-top: 1.6mm; font-family: var(--font-mono); font-size: 7.1pt; }}
.vp-gpu.fit {{ color: var(--positive); }}
.vp-gpu.oom {{ color: var(--fg-3); }}
.vp-svg {{ display: block; width: 100%; height: auto; }}
"""


def build_cover_html() -> str:
    bayer_svg = build_bayer_cover_svg()
    return f"""
<section class="cover-page" id="cover">
  <div>
    <div class="cover-accent-rule"></div>
    <h1 class="cover-title">Math in<br/>Advanced</h1>
  </div>
  <div class="cover-art-wrap">{bayer_svg}</div>
  <div class="cover-mark">CFX</div>
</section>
"""


def build_toc_html(chapters: list[ChapterInfo], page_map: dict[str, str]) -> str:
    rows: list[str] = []
    by_part: dict[int, list[ChapterInfo]] = {}
    for c in chapters:
        by_part.setdefault(c.part, []).append(c)

    for part_id, part_code, part_title in PARTS:
        pchs = by_part.get(part_id, [])
        if not pchs:
            continue
        part_anchor = f"part-{part_id}"
        part_pg = page_map.get(part_anchor, "000")
        rows.append('<div class="toc-part">')
        rows.append(
            f'<a class="toc-part-head" href="#{part_anchor}">'
            f'<span class="tp-code">{html.escape(part_code)}</span>'
            f'<span class="tp-title">{html.escape(part_title)}</span>'
            f'<span class="tp-pg">{part_pg}</span>'
            f"</a>"
        )
        for c in pchs:
            pg = page_map.get(c.id, "000")
            rows.append(
                f'<a class="toc-row" href="#{c.id}">'
                f'<span class="toc-num">{c.num_str}</span>'
                f'<span class="toc-name">{html.escape(c.title)}</span>'
                f'<span class="toc-dots"></span>'
                f'<span class="toc-pg">{pg}</span>'
                f"</a>"
            )
        rows.append("</div>")

    return f"""
<section class="toc-page" id="toc">
  <div class="fm-head">
    <h1 class="fm-title">Contents</h1>
  </div>
  {"".join(rows)}
</section>
"""


def build_part_divider_html(part_id: int, pchs: list[ChapterInfo]) -> str:
    _, part_code, part_title = PART_BY_ID[part_id]
    items = [
        f'<li><span class="pdl-num">{c.num_str}</span><span class="pdl-ttl">{html.escape(c.title)}</span></li>'
        for c in pchs
    ]
    return f"""
<section class="part-divider" id="part-{part_id}">
  <div class="pd-kicker">{html.escape(part_code)}</div>
  <h1 class="pd-title">{html.escape(part_title)}</h1>
  <ul class="pd-list">{"".join(items)}</ul>
</section>
"""


def build_chapter_html(c: ChapterInfo) -> str:
    _, part_code, part_title = PART_BY_ID[c.part]
    outline_html = ""
    if len(c.sections) >= 2:
        sec_lis = "".join(f'<li><a href="#{s.id}">{s.title_html}</a></li>' for s in c.sections)
        outline_html = f'<nav class="ch-outline"><ul>{sec_lis}</ul></nav>'

    return f"""
<article class="chapter" id="{c.id}">
  <header class="ch-head">
    <div class="ch-kicker">
      <span class="ch-num-tab">{html.escape(c.label)}</span>
      <span class="ch-part-tag">{html.escape(part_code)} · {html.escape(part_title)}</span>
    </div>
    <h2>{html.escape(c.title)}</h2>
  </header>
  {outline_html}
  <div class="ch-body">
    {c.body_html}
  </div>
</article>
"""


def build_full_html(
    chapters: list[ChapterInfo],
    page_map: dict[str, str],
    include_probe: bool,
) -> str:
    by_part: dict[int, list[ChapterInfo]] = {}
    for c in chapters:
        by_part.setdefault(c.part, []).append(c)

    chunks = [
        build_cover_html(),
        build_toc_html(chapters, page_map),
    ]
    for part_id, _, _ in PARTS:
        pchs = by_part.get(part_id, [])
        if not pchs:
            continue
        chunks.append(build_part_divider_html(part_id, pchs))
        for c in pchs:
            chunks.append(build_chapter_html(c))

    if include_probe:
        probe_links = ['<a href="#toc">toc</a>']
        for part_id, _, _ in PARTS:
            probe_links.append(f'<a href="#part-{part_id}">part-{part_id}</a>')
        for c in chapters:
            probe_links.append(f'<a href="#{c.id}">{c.id}</a>')
            for s in c.sections:
                probe_links.append(f'<a href="#{s.id}">{s.id}</a>')
        chunks.append(
            f'<section id="__probe" style="break-before:page;font-size:6pt;line-height:1.2">'
            f'{" ".join(probe_links)}</section>'
        )

    katex_css_uri = (AI_COURSE_DIR / "assets" / "katex" / "katex.min.css").resolve().as_uri()
    fonts_uri = (AI_COURSE_DIR / "assets" / "fonts" / "inter").resolve().as_uri()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Math in Advanced</title>
<link rel="stylesheet" href="{katex_css_uri}" />
<style>
{build_css(fonts_uri)}
</style>
</head>
<body>
{"".join(chunks)}
</body>
</html>
"""


def render_html_to_pdf(browser: str, html_path: Path, pdf_path: Path) -> None:
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-extensions",
        "--no-pdf-header-footer",
        "--allow-file-access-from-files",
        "--virtual-time-budget=20000",
        f"--print-to-pdf={str(pdf_path.resolve())}",
        html_path.resolve().as_uri(),
    ]
    proc = run_hidden(cmd)
    if proc.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Headless print-to-pdf failed ({proc.returncode}):\n{proc.stderr}")


def read_anchor_pages(pdf_path: Path) -> tuple[dict[str, int], int]:
    """Read 0-based PDF page indices for every HTML id exported as a PDF named destination."""
    doc = pymupdf.open(str(pdf_path))
    total_pages = len(doc)
    anchor_pages: dict[str, int] = {}
    for name, dest in doc.resolve_names().items():
        if isinstance(dest, dict) and dest.get("page") is not None:
            anchor_pages[name] = int(dest["page"])
    doc.close()
    return anchor_pages, total_pages


def to_roman(n: int) -> str:
    vals = [
        (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
        (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
        (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
    ]
    res = []
    for v, sym in vals:
        while n >= v:
            res.append(sym)
            n -= v
    return "".join(res)


def postprocess_pdf(
    in_pdf: Path,
    out_pdf: Path,
    chapters: list[ChapterInfo],
    anchor_pages: dict[str, int],
) -> dict[str, Any]:
    doc = pymupdf.open(str(in_pdf))
    total = len(doc)

    body_start = anchor_pages.get("part-1", anchor_pages.get(chapters[0].id, 2))
    divider_pages = {0}
    for part_id, _, _ in PARTS:
        p = anchor_pages.get(f"part-{part_id}")
        if p is not None:
            divider_pages.add(p)

    chapter_spans: list[tuple[int, str]] = []
    for c in chapters:
        p = anchor_pages.get(c.id)
        if p is not None:
            chapter_spans.append((p, f"{c.label} · {c.title}"))
    chapter_spans.sort(key=lambda x: x[0])
    chapter_start_pages = {sp for sp, _ in chapter_spans}

    def active_header(pno: int) -> str:
        if pno < body_start:
            return "Contents"
        cur = ""
        for sp, ttl in chapter_spans:
            if sp <= pno:
                cur = ttl
            else:
                break
        return cur

    font_file = None
    for candidate in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if os.path.isfile(candidate):
            font_file = candidate
            break

    margin_x = 11.0 * 72.0 / 25.4
    header_y = 10.0 * 72.0 / 25.4
    rule_y = 12.6 * 72.0 / 25.4
    footer_offset = 8.0 * 72.0 / 25.4
    footer_rule_offset = 12.6 * 72.0 / 25.4
    measure_font = pymupdf.Font(fontfile=font_file) if font_file else pymupdf.Font("helv")

    fg_muted = (0x52 / 255.0, 0x4D / 255.0, 0x47 / 255.0)
    fg_dark = (0x14 / 255.0, 0x14 / 255.0, 0x12 / 255.0)
    accent_rgb = (0x66 / 255.0, 0x49 / 255.0, 0x32 / 255.0)
    line_rgb = (0xC4 / 255.0, 0xBF / 255.0, 0xB7 / 255.0)
    anchor_rgb = (253 / 255.0, 253 / 255.0, 253 / 255.0)

    for pno in range(total):
        page = doc[pno]
        w = page.rect.width
        h = page.rect.height
        # Invisible full-page vector anchor locks e-ink / Kindle Scribe 1:1 framing.
        page.draw_rect(pymupdf.Rect(1.0, 1.0, w - 1.0, h - 1.0), color=anchor_rgb, width=0.5)
        if pno in divider_pages:
            continue

        footer_y = h - footer_offset
        footer_rule_y = h - footer_rule_offset
        hdr_right = active_header(pno)
        if len(hdr_right) > 58:
            hdr_right = hdr_right[:58].rsplit(" ", 1)[0].rstrip(",;:-& ") + "…"

        is_opener = pno in chapter_start_pages or pno == anchor_pages.get("toc")

        fontname = "helv"
        if font_file:
            page.insert_font(fontname="ui", fontfile=font_file)
            fontname = "ui"

        if not is_opener:
            page.insert_text(
                pymupdf.Point(margin_x, header_y),
                "Math in Advanced",
                fontsize=7.6,
                fontname=fontname,
                color=fg_muted,
            )
            hdr_w = measure_font.text_length(hdr_right, fontsize=7.6)
            page.insert_text(
                pymupdf.Point(w - margin_x - hdr_w, header_y),
                hdr_right,
                fontsize=7.6,
                fontname=fontname,
                color=fg_dark,
            )
            page.draw_line(
                pymupdf.Point(margin_x, rule_y),
                pymupdf.Point(w - margin_x, rule_y),
                color=line_rgb,
                width=0.6,
            )

        pg_lbl = to_roman(pno) if pno < body_start else str(pno - body_start + 1)
        page.draw_line(
            pymupdf.Point(margin_x, footer_rule_y),
            pymupdf.Point(w - margin_x, footer_rule_y),
            color=line_rgb,
            width=0.5,
        )
        pg_w = measure_font.text_length(pg_lbl, fontsize=9.0)
        page.insert_text(
            pymupdf.Point(w - margin_x - pg_w, footer_y),
            pg_lbl,
            fontsize=9.0,
            fontname=fontname,
            color=accent_rgb if pno >= body_start else fg_muted,
        )

    # Hierarchical 3-level PDF bookmarks
    toc: list[list[Any]] = [[1, "Cover", 1]]
    if "toc" in anchor_pages:
        toc.append([1, "Contents", anchor_pages["toc"] + 1])

    by_part: dict[int, list[ChapterInfo]] = {}
    for c in chapters:
        by_part.setdefault(c.part, []).append(c)

    for part_id, part_code, part_title in PARTS:
        pchs = by_part.get(part_id, [])
        if not pchs:
            continue
        p_page = anchor_pages.get(f"part-{part_id}", anchor_pages.get(pchs[0].id, body_start))
        toc.append([1, f"{part_code} · {part_title}", p_page + 1])
        for c in pchs:
            c_page = anchor_pages.get(c.id, p_page)
            toc.append([2, f"{c.num_str} · {c.title}", c_page + 1])
            for s in c.sections:
                s_page = anchor_pages.get(s.id, c_page)
                toc.append([3, s.title, s_page + 1])

    doc.set_toc(toc)

    try:
        labels = [
            {"startpage": 0, "prefix": "Cover", "style": "", "firstpagenum": 1},
            {"startpage": 1, "prefix": "", "style": "r", "firstpagenum": 1},
            {"startpage": body_start, "prefix": "", "style": "D", "firstpagenum": 1},
        ]
        doc.set_page_labels(labels)
    except Exception as exc:
        print(f"Warning: could not set PDF page labels: {exc}", file=sys.stderr)

    doc.set_metadata(
        {
            "title": "Math in Advanced",
            "author": "CFX Modelling",
            "subject": "Part I: Linear Theory Spine (Field Guide + Ch 1-12) & Part II: Narrative Biography, 2012-December 2026 (Ch 13-23)",
            "keywords": "LLM, Transformer, Attention, Scaling Laws, Alignment, Interpretability, AI History",
            "creator": "CFX",
        }
    )

    doc.save(str(out_pdf), garbage=4, deflate=True)
    doc.close()
    return {
        "total_pages": total,
        "body_start_index": body_start,
        "arabic_pages": total - body_start,
        "bookmarks": len(toc),
    }


def main() -> None:
    ch_nums = ([0] if (CHAPTERS_DIR / "ch00.md").is_file() else []) + list(range(1, 24))
    print(f"[1/5] Loading {len(ch_nums)} chapters...")
    chapters = [parse_chapter(i) for i in ch_nums]
    total_words = sum(c.word_count for c in chapters)
    print(f"      Loaded {len(chapters)} chapters ({total_words:,} words).")

    print("[2/5] Pre-rendering KaTeX equations via local ai-course/assets/katex/katex.min.js...")
    delim = "\n<!--__CH_SPLIT_9F3A__-->\n"
    blob_parts = [c.body_html for c in chapters]
    rendered_blob, kstats = prerender_katex_html(delim.join(blob_parts))
    pieces = rendered_blob.split(delim)
    for c, html_piece in zip(chapters, pieces):
        c.body_html = glue_inline_katex_punct(html_piece)
    print(
        f"      Rendered {kstats.get('inlineCount', 0)} inline + {kstats.get('displayCount', 0)} display "
        f"equations (errors: {kstats.get('errorCount', 0)})."
    )

    browser = find_browser()
    print(f"[3/5] Pass 1 headless render via {Path(browser).name}...")
    with tempfile.TemporaryDirectory(prefix="llm_book_pdf_") as tmpdir:
        tmp = Path(tmpdir)
        pass1_html = tmp / "pass1.html"
        pass2_html = tmp / "pass2.html"
        pass1_pdf = tmp / "pass1.pdf"
        pass2_pdf = tmp / "pass2.pdf"

        placeholder_map = {c.id: "000" for c in chapters}
        for part_id, _, _ in PARTS:
            placeholder_map[f"part-{part_id}"] = "000"

        pass1_html.write_text(build_full_html(chapters, placeholder_map, include_probe=True), encoding="utf-8")
        render_html_to_pdf(browser, pass1_html, pass1_pdf)
        anchor_pages, p1_total = read_anchor_pages(pass1_pdf)
        body_start = anchor_pages.get("part-1", anchor_pages.get(chapters[0].id, 2))
        print(
            f"      Pass 1 complete ({p1_total - 1} content pages, {len(anchor_pages)} anchors mapped, "
            f"body starts at PDF page {body_start + 1})."
        )

        real_map = {
            k: (str(pno - body_start + 1) if pno >= body_start else to_roman(max(1, pno)))
            for k, pno in anchor_pages.items()
        }

        print("[4/5] Pass 2 headless render with verified TOC page numbers...")
        pass2_html.write_text(build_full_html(chapters, real_map, include_probe=False), encoding="utf-8")
        render_html_to_pdf(browser, pass2_html, pass2_pdf)

        doc2 = pymupdf.open(str(pass2_pdf))
        p2_total = len(doc2)
        doc2.close()
        if p2_total != p1_total - 1:
            print(f"      Stabilizing page shift ({p2_total} vs {p1_total - 1})...")
            pass1_html.write_text(build_full_html(chapters, real_map, include_probe=True), encoding="utf-8")
            render_html_to_pdf(browser, pass1_html, pass1_pdf)
            anchor_pages, p1_total = read_anchor_pages(pass1_pdf)
            body_start = anchor_pages.get("part-1", anchor_pages.get(chapters[0].id, 2))
            real_map = {
                k: (str(pno - body_start + 1) if pno >= body_start else to_roman(max(1, pno)))
                for k, pno in anchor_pages.items()
            }
            pass2_html.write_text(build_full_html(chapters, real_map, include_probe=False), encoding="utf-8")
            render_html_to_pdf(browser, pass2_html, pass2_pdf)

        print("[5/5] Stamping running headers/footers, PDF bookmarks, and Page Labels...")
        info = postprocess_pdf(pass2_pdf, OUT_PDF, chapters, anchor_pages)

    size_mb = OUT_PDF.stat().st_size / (1024 * 1024)
    print(
        f"DONE! Saved {OUT_PDF}\n"
        f"      Total PDF pages : {info['total_pages']} (Cover + {info['body_start_index'] - 1} front-matter + {info['arabic_pages']} body pages)\n"
        f"      PDF Bookmarks   : {info['bookmarks']}\n"
        f"      File size       : {size_mb:.2f} MB"
    )


if __name__ == "__main__":
    main()
