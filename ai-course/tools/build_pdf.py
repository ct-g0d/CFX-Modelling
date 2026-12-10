#!/usr/bin/env python3
"""
Build the complete English Paper Edition PDF of the CFX LLM Course (v5.0).

Visual System: Pure-white adaptation of the ct-node / Slopalytics editorial design:
  - Pure #ffffff canvas, warm #e8e4df / #ccc5be hairlines, zero card clutter
  - DM Sans + IBM Plex Mono (tabular numerals) with local Inter / Cascadia Mono fallback
  - Warm charcoal ink (#20201e), muted stone (#625d57 / #77716c), bronze accent (#806047)
  - Bayer-dithered cover graphic + ultra-sleek hairline data plates (Figures 1.1..21.1)
  - All 3,925 KaTeX equations pre-rendered via local assets/katex/katex.min.js
  - All 58 collapsible deep-dive blocks expanded inline as borderless hairline sidebars
  - All self-check quizzes rendered inline with worked explanations directly beneath each question
  - Hierarchical PDF bookmarks, Roman/Arabic PDF Page Labels, and chapter running headers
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
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "LLM_Foundations_and_Frontier_Theory_Paper_Edition.pdf"
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

PARTS = [
    (0, "Part 0", "Orientation & Primer"),
    (1, "Part I", "Core Foundations"),
    (2, "Part II", "Training & Inference Theory"),
    (3, "Part III", "Frontier Architecture & Systems"),
    (4, "Part IV", "Reasoning, Safety & Frontier"),
    (9, "Appendices", "Glossary, Exam & Cheat Sheet"),
]
PART_BY_ID = {p[0]: p for p in PARTS}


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


def load_english_modules() -> list[dict[str, Any]]:
    js = r"""
const fs = require('fs');
const items = [];
const enMap = {};
global.COURSE = {
  items, enMap,
  register(o) { items.push(o); },
  registerEn(o) { enMap[o.id] = o; }
};
eval(fs.readFileSync(process.argv[1], 'utf8'));
eval(fs.readFileSync(process.argv[2], 'utf8'));
const out = items.map(m => {
  const e = enMap[m.id] || {};
  return {
    id: m.id,
    part: m.part,
    num: String(m.num || ''),
    title: e.title || m.en || m.title,
    minutes: m.minutes || 0,
    tags: e.tags || m.tags || [],
    body: e.body || m.body || ''
  };
});
process.stdout.write(JSON.stringify(out));
"""
    proc = run_hidden(
        [
            "node",
            "-e",
            js,
            str(ROOT / "assets" / "course-bundle.js"),
            str(ROOT / "assets" / "course-bundle-en.js"),
        ]
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed loading course bundles:\n{proc.stderr}")
    return json.loads(proc.stdout)


def prerender_katex_html(html_text: str) -> tuple[str, dict[str, int]]:
    """Pre-render all \\[...\\] and \\(...\\) expressions in HTML via local KaTeX in Node."""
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
    proc = run_hidden(["node", "-e", js, str(ROOT / "assets" / "katex" / "katex.min.js")], input_text=html_text)
    if proc.returncode != 0:
        raise RuntimeError(f"KaTeX pre-rendering failed:\n{proc.stderr}")
    stats = json.loads(proc.stderr.strip() or "{}")
    return proc.stdout, stats


# ---------------------------------------------------------------------------
# Signature ct-node Bayer-Dithered SVG Generator (for Cover Hero Graphic)
# ---------------------------------------------------------------------------

def build_bayer_cover_svg() -> str:
    """
    Generate an ultra-fine Bayer-4x4 dithered twin crossing wave artwork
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


# ---------------------------------------------------------------------------
# Static Publication-Grade Figure Plates (ct-node sleek hairline style)
# ---------------------------------------------------------------------------

def render_viz_softmax() -> str:
    tokens = [
        ('"cat"', 3.2),
        ('"dog"', 2.5),
        ('"fox"', 1.4),
        ('"robot"', 0.5),
        ('"moon"', -0.2),
        ('"chair"', -1.1),
    ]
    panels = []
    for label, temp in [("T = 0.40 · Sharp", 0.40), ("T = 1.00 · Standard", 1.00), ("T = 1.80 · Flat", 1.80)]:
        scaled = [z / temp for _, z in tokens]
        mx = max(scaled)
        exps = [math.exp(v - mx) for v in scaled]
        s = sum(exps)
        probs = [e / s for e in exps]
        cum = 0.0
        kept = 0
        in_nuc = []
        for idx, p in enumerate(probs):
            keep = (idx == 0) or (cum < 0.90 - 1e-9)
            if keep:
                kept += 1
            cum += p
            in_nuc.append(keep)
        H = -sum(p * math.log2(p) for p in probs if p > 1e-12)
        eff = 2 ** H
        rows_html = []
        for (tok, z), p, keep in zip(tokens, probs, in_nuc):
            pct = p * 100
            cut_cls = "" if keep else " cut"
            rows_html.append(
                f'<div class="vp-bar-row{cut_cls}">'
                f'<span class="vp-tok">{html.escape(tok)}</span>'
                f'<div class="vp-track"><div class="vp-fill" style="width:{max(pct, 1.0):.1f}%"></div></div>'
                f'<span class="vp-pct">{pct:4.1f}%</span>'
                f'</div>'
            )
        panels.append(
            f'<div class="vp-col">'
            f'<div class="vp-col-head">{label}</div>'
            f'<div class="vp-bars">{"".join(rows_html)}</div>'
            f'<div class="vp-mini-stats">'
            f'<span>H <b>{H:.2f}b</b></span>'
            f'<span>2<sup>H</sup> <b>{eff:.2f}</b></span>'
            f'<span>Kept <b>{kept}/6</b></span>'
            f'</div>'
            f'</div>'
        )

    return f"""
<figure class="viz-plate">
  <figcaption class="vp-head">
    <div class="vp-head-top">
      <span class="vp-fig">Figure 1.1</span>
      <span class="vp-title">Softmax Temperature &amp; Top-p Nucleus Sampling</span>
      <span class="vp-meta">p = 0.90 · 6 candidate tokens</span>
    </div>
    <span class="vp-sub">Prompt: "The curious ___ jumped over the wall." Raw logits: cat (3.2), dog (2.5), fox (1.4), robot (0.5), moon (−0.2), chair (−1.1). Muted bars are truncated outside the 90% nucleus. Entropy H is in bits (base-2 log); 2<sup>H</sup> is the effective candidate count.</span>
  </figcaption>
  <div class="vp-body vp-grid-3">
    {"".join(panels)}
  </div>
</figure>
"""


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

    def build_matrix(scaled: bool, title: str, caption: str) -> str:
        mult = 1.0 if scaled else math.sqrt(dk)
        head = "<tr><th>Q \\ K</th>" + "".join(f"<th>{t}</th>" for t in toks) + "</tr>"
        rows = []
        last_row_H = 0.0
        last_row_w: list[float] = []
        for i, qtok in enumerate(toks):
            scores = [-1e9 if j > i else base[i][j] * mult for j in range(len(toks))]
            valid_scores = [scores[j] for j in range(i + 1)]
            mx = max(valid_scores)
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
                    # Warm bronze / olive shading on pure white matching ct-node light theme
                    alpha = min(0.46, 0.03 + v * 0.44)
                    bg = f"rgba(128, 96, 71, {alpha:.2f})" if scaled else f"rgba(184, 93, 59, {alpha:.2f})"
                    bold = ' style="font-weight:600;background:' + bg + '"' if v >= 0.35 else f' style="background:{bg}"'
                    cells.append(f"<td{bold}>{v:.2f}</td>")
            sel = ' class="vp-row-hi"' if i == 4 else ""
            rows.append(f'<tr{sel}><th class="vp-rq">{qtok}</th>{"".join(cells)}</tr>')
        if scaled:
            cap_text = (
                f'Variance stays O(1); query "it" spreads mass smoothly across '
                f'"cat" ({last_row_w[1]:.2f}), "it" ({last_row_w[4]:.2f}), and "sat" ({last_row_w[2]:.2f}), '
                f'preserving gradients.'
            )
        else:
            cap_text = (
                f'Without 1/√d<sub>k</sub> scaling, dot products inflate by √d<sub>k</sub> and softmax '
                f'collapses to a near-one-hot spike on "cat" ({last_row_w[1]:.2f}), starving gradients.'
            )
        return (
            f'<div class="vp-col">'
            f'<div class="vp-col-head">{title}</div>'
            f'<table class="vp-mat"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'
            f'<p class="vp-cap">{cap_text} Row "it" entropy: <b>{last_row_H:.2f} bits</b>.</p>'
            f'</div>'
        )

    left = build_matrix(True, "Scaled Causal Attention (÷ √d<sub>k</sub>, d<sub>k</sub> = 64)", "")
    right = build_matrix(False, "Unscaled Causal Attention (d<sub>k</sub> = 64)", "")
    return f"""
<figure class="viz-plate">
  <figcaption class="vp-head">
    <div class="vp-head-top">
      <span class="vp-fig">Figure 3.1</span>
      <span class="vp-title">Scaled Dot-Product Attention &amp; Causal Masking</span>
      <span class="vp-meta">d<sub>k</sub> = 64 · causal lower triangle</span>
    </div>
    <span class="vp-sub">Comparison of causal attention weights on "The cat sat on it" with and without 1/√d<sub>k</sub> variance stabilization (hatched cells are masked to −∞).</span>
  </figcaption>
  <div class="vp-body vp-grid-2">
    {left}
    {right}
  </div>
</figure>
"""


def render_viz_vram() -> str:
    P = 7.0
    ctx_k = 8.0
    L = round(16 + 16 * (P / 7.0) ** 0.6)
    d = max(512, round(math.sqrt(0.92 * P * 1e9 / (12 * L)) / 128) * 128)

    scenarios = [
        (
            "Full Training · bf16 weights + fp32 AdamW",
            [
                ("Weights (bf16)", P * 2.0, "#20201e"),
                ("Gradients (bf16)", P * 2.0, "#806047"),
                ("AdamW states (fp32)", P * 12.0, "#b85d3b"),
                ("Activations (ckpt)", (2 * L * (ctx_k * 1024) * d) / 1e9, "#b07312"),
            ],
        ),
        (
            "Inference · bf16 weights + 4:1 GQA KV cache",
            [
                ("Weights (bf16)", P * 2.0, "#20201e"),
                ("KV cache (bf16, GQA)", (2 * L * (d / 4) * (ctx_k * 1024) * 2) / 1e9, "#4f8c1f"),
                ("Runtime buffer", max(0.8, P * 2.0 * 0.08), "#806047"),
            ],
        ),
        (
            "Inference · int4 weights + 4:1 GQA KV cache",
            [
                ("Weights (int4)", P * 0.55, "#20201e"),
                ("KV cache (bf16, GQA)", (2 * L * (d / 4) * (ctx_k * 1024) * 2) / 1e9, "#4f8c1f"),
                ("Runtime buffer", max(0.8, P * 0.55 * 0.08), "#806047"),
            ],
        ),
    ]
    gpus = [("RTX 4090 · 24 GB", 24), ("A6000 / L40 · 48 GB", 48), ("H100 · 80 GB", 80)]
    blocks = []
    for title, parts in scenarios:
        tot = sum(gb for _, gb, _ in parts)
        tot_disp = sum(round(gb, 1) for _, gb, _ in parts)
        segs = "".join(
            f'<div class="vp-seg" style="width:{gb / tot * 100:.2f}%;background:{col}"></div>'
            for _, gb, col in parts
        )
        leg = "".join(
            f'<span class="vp-leg"><i style="background:{col}"></i>{name} <b>{gb:.1f} GB</b></span>'
            for name, gb, col in parts
        )
        badges = "".join(
            f'<span class="vp-gpu {"fit" if tot <= cap * 0.94 else "oom"}">{gname} · <b>{"Fits" if tot <= cap * 0.94 else "OOM"}</b></span>'
            for gname, cap in gpus
        )
        blocks.append(
            f'<div class="vp-vram-row">'
            f'<div class="vp-vram-top"><span class="vp-vram-lbl">{title}</span><span class="vp-vram-tot">{tot_disp:.1f} GB</span></div>'
            f'<div class="vp-stack">{segs}</div>'
            f'<div class="vp-leg-row">{leg}</div>'
            f'<div class="vp-gpu-row">{badges}</div>'
            f'</div>'
        )

    return f"""
<figure class="viz-plate">
  <figcaption class="vp-head">
    <div class="vp-head-top">
      <span class="vp-fig">Figure 4.1</span>
      <span class="vp-title">Transformer Memory (VRAM) Breakdown</span>
      <span class="vp-meta">7B parameters · 8K context · B = 1</span>
    </div>
    <span class="vp-sub">Contrasting full mixed-precision AdamW training against bf16 and int4 inference with 4:1 GQA KV cache. Training is dominated by fp32 optimizer states (12 bytes/param).</span>
  </figcaption>
  <div class="vp-body vp-vram-list">
    {"".join(blocks)}
  </div>
</figure>
"""


def render_viz_roofline() -> str:
    x0, x1, y0, y1 = 62.0, 616.0, 200.0, 22.0

    def lx(v: float) -> float:
        return x0 + (math.log10(max(0.8, v)) - math.log10(0.8)) / (math.log10(2048) - math.log10(0.8)) * (x1 - x0)

    def ly(v: float) -> float:
        return y0 - (math.log10(max(1.0, v)) - math.log10(1.0)) / (math.log10(2000) - math.log10(1.0)) * (y0 - y1)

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

    curves = [
        ("H100 SXM · 989 TFLOP/s · 3.35 TB/s", 989.0, 3.35, "#20201e", "1.9", ""),
        ("RTX 4090 · 165 TFLOP/s · 1.00 TB/s", 165.0, 1.00, "#806047", "1.5", ' stroke-dasharray="5 3"'),
    ]
    for name, peak, bw, col, sw, dash in curves:
        ridge = peak / bw
        rx, ry = lx(ridge), ly(peak)
        if 0.8 * bw < 1.0:
            sx0, sy0 = lx(1.0 / bw), y0
        else:
            sx0, sy0 = x0, ly(0.8 * bw)
        svg.append(f'<polyline points="{sx0:.1f},{sy0:.1f} {rx:.1f},{ry:.1f} {x1:.1f},{ry:.1f}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}/>')
        svg.append(f'<line x1="{rx:.1f}" y1="{ry:.1f}" x2="{rx:.1f}" y2="{y0:.1f}" stroke="{col}" stroke-opacity="0.32" stroke-dasharray="2 3" stroke-width="0.9"/>')
        lbl_y = ry - 7 if peak > 500 else ry + 13
        lbl_x = x1 - 4
        svg.append(
            f'<text x="{lbl_x:.1f}" y="{lbl_y:.1f}" text-anchor="end" fill="{col}" '
            f'stroke="#ffffff" stroke-width="3.5" paint-order="stroke" stroke-linejoin="round" '
            f'font-family="DM Sans,Inter,sans-serif" font-size="9.6" font-weight="500">{name}</text>'
        )

    ops = [
        (1, 3.35, "#b85d3b", "Decode B=1 · 3.35 TFLOP/s (0.34% util)", "start", 10, 14),
        (32, 107.2, "#b07312", "Batched decode B=32 · 107 TFLOP/s", "end", -9, -8),
        (512, 989.0, "#4f8c1f", "Prefill B=512 · 989 TFLOP/s (compute-bound)", "end", 56, 17),
    ]
    for ai, perf, col, lbl, anchor, dx, dy in ops:
        px, py = lx(ai), ly(perf)
        svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.6"/>')
        svg.append(
            f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" fill="{col}" '
            f'stroke="#ffffff" stroke-width="4" paint-order="stroke" stroke-linejoin="round" '
            f'font-family="DM Sans,Inter,sans-serif" font-size="9.4" font-weight="500">{lbl}</text>'
        )

    rx_4090 = lx(165.0 / 1.00)
    rx_h100 = lx(989.0 / 3.35)
    svg.append(f'<text x="{rx_4090 - 4:.1f}" y="{y0 - 6:.1f}" text-anchor="end" fill="#806047" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.0">I*≈165</text>')
    svg.append(f'<text x="{rx_h100 + 4:.1f}" y="{y0 - 6:.1f}" text-anchor="start" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.0">I*≈295</text>')
    svg.append(f'<text x="{(x0 + x1) / 2:.1f}" y="234" text-anchor="middle" fill="#625d57" font-family="DM Sans,Inter,sans-serif" font-size="10.5">Arithmetic Intensity (FLOP/Byte ≈ tokens per weight load B, log scale)</text>')
    svg.append(f'<text x="16" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" fill="#625d57" font-family="DM Sans,Inter,sans-serif" font-size="10.5" transform="rotate(-90 16 {(y0 + y1) / 2:.1f})">Attainable TFLOP/s (log)</text>')

    return f"""
<figure class="viz-plate">
  <figcaption class="vp-head">
    <div class="vp-head-top">
      <span class="vp-fig">Figure 10.1</span>
      <span class="vp-title">Roofline Model: Memory Bandwidth Wall vs. Peak Compute</span>
      <span class="vp-meta">bf16 linear layer · log-log</span>
    </div>
    <span class="vp-sub">Single-request decode (B = 1) sits deep on the memory-bandwidth slope; batching past the hardware ridge point I* enters the compute-bound ceiling.</span>
  </figcaption>
  <div class="vp-body">
    <svg class="vp-svg" viewBox="0 0 640 244" xmlns="http://www.w3.org/2000/svg">{"".join(svg)}</svg>
  </div>
</figure>
"""


def render_viz_ssm() -> str:
    a, D = -1.0, 0.50
    abar = math.exp(a * D)
    bbar = (abar - 1.0) / a
    half = math.log(2) / (-a * D)

    x0, x1, y0, y1, tmax = 34.0, 290.0, 144.0, 16.0, 2.2
    sx = lambda t: x0 + (t / tmax) * (x1 - x0)
    sy = lambda y: y0 - y * (y0 - y1)

    curve = [f"{sx(i / 60 * tmax):.1f},{sy(math.exp(a * i / 60 * tmax)):.1f}" for i in range(61)]
    shade = [f"{sx(0):.1f},{y0:.1f}"] + [
        f"{sx(i / 36 * D):.1f},{sy(math.exp(a * i / 36 * D)):.1f}" for i in range(37)
    ] + [f"{sx(D):.1f},{y0:.1f}"]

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
        f'<text x="{x1 + 3:.1f}" y="{y0 + 3:.1f}" text-anchor="start" fill="#625d57" font-family="DM Sans,Inter,sans-serif" font-size="9.2" font-style="italic">τ</text>'
        f'<text x="{sx(1.35):.1f}" y="{sy(math.exp(-1.35)) - 8:.1f}" fill="#625d57" font-family="DM Sans,Inter,sans-serif" font-size="9.5">e<tspan baseline-shift="super" font-size="72%">aτ</tspan></text>'
        f'<text x="46.5" y="103.0" text-anchor="start" fill="#4f8c1f" font-family="IBM Plex Mono,Consolas,monospace" font-size="9" font-weight="500">b={bbar:.2f}</text>'
        f'<line x1="46.6" y1="94.8" x2="51.8" y2="94.8" stroke="#4f8c1f" stroke-width="0.9"/>'
    )

    N = 10
    series = [
        ("Δ=0.25 · retain", 0.25, "#2d7a5b"),
        ("Δ=0.50 · balanced", 0.50, "#806047"),
        ("Δ=1.20 · overwrite", 1.20, "#b85d3b"),
    ]
    all_vals = []
    for _, d_val, _ in series:
        ab = math.exp(a * d_val)
        bb = (ab - 1.0) / a
        all_vals.append([ab ** k * bb for k in range(N)])
    ymax = 0.80

    svg2 = [
        f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#ccc5be" stroke-width="1"/>',
        f'<line x1="{x0}" y1="{y1}" x2="{x0}" y2="{y0}" stroke="#ccc5be" stroke-width="1"/>',
        f'<line x1="{x0}" y1="{(y0+y1)/2:.1f}" x2="{x1}" y2="{(y0+y1)/2:.1f}" stroke="#e8e4df" stroke-width="0.8" stroke-dasharray="3 5"/>',
        f'<text x="{x0 - 6}" y="{y1 + 4}" text-anchor="end" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.2">0.8</text>',
        f'<text x="{x0 - 6}" y="{(y0+y1)/2 + 3.2:.1f}" text-anchor="end" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.2">0.4</text>',
        f'<text x="{x0 - 6}" y="{y0 + 3}" text-anchor="end" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9.2">0</text>',
        f'<text x="{x1 + 3:.1f}" y="{y0 + 14:.1f}" text-anchor="start" fill="#625d57" font-family="DM Sans,Inter,sans-serif" font-size="9.2" font-style="italic">k</text>',
    ]
    step_w = (x1 - x0 - 14) / (N - 1)
    for k in range(N):
        xk = x0 + 7 + k * step_w
        svg2.append(f'<text x="{xk:.1f}" y="{y0 + 14}" text-anchor="middle" fill="#77716c" font-family="IBM Plex Mono,Consolas,monospace" font-size="9">{k}</text>')
    for (lbl, _, col), vals in zip(series, all_vals):
        pts = [f"{x0 + 7 + k * step_w:.1f},{y0 - (v / ymax) * (y0 - y1):.1f}" for k, v in enumerate(vals)]
        svg2.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="1.6"/>')
        for k, v in enumerate(vals):
            px = x0 + 7 + k * step_w
            py = y0 - (v / ymax) * (y0 - y1)
            svg2.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.3" fill="{col}"/>')
    for idx, (lbl, _, col) in enumerate(series):
        ly_leg = y1 + 10 + idx * 14
        svg2.append(f'<line x1="168" y1="{ly_leg - 3}" x2="182" y2="{ly_leg - 3}" stroke="{col}" stroke-width="1.8"/>')
        svg2.append(f'<text x="187" y="{ly_leg}" fill="{col}" font-family="DM Sans,Inter,sans-serif" font-size="9.2" font-weight="500">{lbl}</text>')

    return f"""
<figure class="viz-plate">
  <figcaption class="vp-head">
    <div class="vp-head-top">
      <span class="vp-fig">Figure 21.1</span>
      <span class="vp-title">SSM Zero-Order Hold &amp; Selective Memory Decay</span>
      <span class="vp-meta">a = −1 · b = 1 · Δ = 0.50 · \\(\\bar{{a}}\\) = {abar:.3f} · t½ ≈ {half:.1f}</span>
    </div>
    <span class="vp-sub">Shaded integral \\(\\bar{{b}} = \\int_0^\\Delta e^{{a\\tau}}\\,d\\tau = {bbar:.3f}\\) (for \\(b = 1\\)). Larger \\(\\Delta\\) writes new tokens aggressively; smaller \\(\\Delta\\) preserves long-range hidden state.</span>
  </figcaption>
  <div class="vp-body vp-grid-2">
    <div class="vp-col">
      <div class="vp-col-head">Continuous Kernel e<sup>aτ</sup> &amp; Integral [0, Δ]</div>
      <svg class="vp-svg" viewBox="0 0 304 164" xmlns="http://www.w3.org/2000/svg">{svg1}</svg>
    </div>
    <div class="vp-col">
      <div class="vp-col-head">Discrete Impulse Response \\(\\bar{{a}}^k \\cdot \\bar{{b}}\\) (by Step \\(\\Delta\\))</div>
      <svg class="vp-svg" viewBox="0 0 304 164" xmlns="http://www.w3.org/2000/svg">{"".join(svg2)}</svg>
    </div>
  </div>
</figure>
"""


VIZ_RENDERERS = {
    "softmax": render_viz_softmax,
    "attention": render_viz_attention,
    "vram": render_viz_vram,
    "roofline": render_viz_roofline,
    "ssm": render_viz_ssm,
}


# ---------------------------------------------------------------------------
# Module HTML Transformation
# ---------------------------------------------------------------------------

def chapter_label(m: dict[str, Any]) -> str:
    num = m["num"]
    if num == "00":
        return "Module 00"
    if num == "P":
        return "Primer"
    if num in ("A", "E", "F"):
        return f"Appendix {num}"
    return f"Chapter {num}"


def plain_bookmark_title(raw: str) -> str:
    """Convert any inline \\(...\\) LaTeX inside a heading into clean Unicode for PDF bookmarks."""
    s = re.sub(r"\\times\b", "×", raw)
    s = re.sub(r"\\mathcal\{([A-Za-z])\}", r"\1", s)
    s = s.replace("^2", "²")
    s = re.sub(r"\\\(|\\\)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def transform_module(m: dict[str, Any]) -> dict[str, Any]:
    soup = BeautifulSoup(m["body"], "lxml")
    body_root = soup.body if soup.body else soup

    # 0. Strip hover-only tooltip attributes (data-d / data-tterm) BEFORE KaTeX runs
    #    so math inside data-d attributes never breaks HTML attribute quotes.
    for span_t in body_root.find_all("span", class_="t"):
        for attr in ("data-d", "data-tterm"):
            if span_t.has_attr(attr):
                del span_t[attr]

    # Fix stray un-delimited source typos outside code/pre and outside \(...\)/\[...\]
    math_split = re.compile(r"(\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\])")
    for node in list(body_root.descendants):
        if isinstance(node, str) and node.parent and node.parent.name not in ("code", "pre", "script", "style"):
            txt = str(node)
            if r"\to " in txt or r"\$" in txt:
                parts = math_split.split(txt)
                for pi in range(0, len(parts), 2):
                    parts[pi] = parts[pi].replace(r" \to ", " → ").replace(r"\$", "$")
                fixed = "".join(parts)
                if fixed != txt:
                    node.replace_with(fixed)

    sections: list[dict[str, str]] = []
    for idx, h3 in enumerate(body_root.find_all("h3"), start=1):
        sid = f"{m['id']}-s{idx}"
        h3["id"] = sid
        # Normalize source typo like "9. 5 Chat template" -> "9.5 Chat template"
        if h3.contents and isinstance(h3.contents[0], str):
            fixed_h = re.sub(r"^(\d+)\.\s+5\s+", r"\1.5 ", str(h3.contents[0]))
            if fixed_h != str(h3.contents[0]):
                h3.contents[0].replace_with(fixed_h)
        raw_text = h3.get_text(" ", strip=True)
        raw_html = h3.decode_contents().strip()
        sections.append(
            {
                "id": sid,
                "title": plain_bookmark_title(raw_text),
                "title_html": raw_html,
            }
        )

    for viz in body_root.find_all("div", class_="viz"):
        kind = viz.get("data-viz", "")
        if kind in VIZ_RENDERERS:
            frag = BeautifulSoup(VIZ_RENDERERS[kind](), "lxml")
            fig = frag.find("figure")
            if fig:
                viz.replace_with(fig)

    for acc in body_root.find_all("div", class_="acc"):
        acc_body = acc.find("div", class_="acc-body")
        # Drop empty collapsible blocks (e.g., empty placeholder in Ch. 05)
        if not acc_body or not acc_body.get_text(" ", strip=True):
            acc.decompose()
            continue
        title = acc.get("data-t", "Deep Dive")
        badge = acc.get("data-badge", "Optional")
        # Strip redundant leading "Optional · " when badge already says Optional
        clean_title = title.strip()
        if badge.lower() == "optional":
            for pref in ("Optional · ", "Optional·", "Optional: ", "Optional - "):
                if clean_title.lower().startswith(pref.lower()):
                    clean_title = clean_title[len(pref):].strip()
                    break
        aside = soup.new_tag("aside")
        aside["class"] = ["deep-dive"]
        if len(acc.get_text(" ", strip=True)) < 760:
            aside["class"].append("keep-together")

        head = soup.new_tag("div")
        head["class"] = ["dd-head"]
        b_span = soup.new_tag("span")
        b_span["class"] = ["dd-badge"]
        b_span.string = badge
        t_span = soup.new_tag("span")
        t_span["class"] = ["dd-title"]
        t_span.string = clean_title
        head.append(b_span)
        head.append(t_span)
        aside.append(head)

        inner = soup.new_tag("div")
        inner["class"] = ["dd-body"]
        if acc_body:
            for child in list(acc_body.contents):
                inner.append(child.extract())
        aside.append(inner)
        acc.replace_with(aside)

    def _visible_len(el) -> int:
        txt = el.get_text(" ", strip=True)
        txt = re.sub(r"\\[a-zA-Z]+", "", txt)
        txt = re.sub(r"[{}^_\\]", "", txt)
        return len(re.sub(r"\s+", " ", txt).strip())

    for blk in body_root.find_all(class_=lambda c: c and ("blk" in c.split() or "bridge" in c.split())):
        has_block_media = bool(blk.find(["table", "pre"]) or blk.find(class_="viz"))
        if not has_block_media and _visible_len(blk) < 860:
            cls = blk.get("class", [])
            if "keep-together" not in cls:
                blk["class"] = cls + ["keep-together"]
        # Prevent single orphan trailing bullet inside multi-item .blk lists
        for lst in blk.find_all(["ul", "ol"], recursive=False):
            items = lst.find_all("li", recursive=False)
            if len(items) >= 3 and _visible_len(items[-1]) < 260:
                c1 = items[-2].get("class", [])
                if "keep-after" not in c1:
                    items[-2]["class"] = c1 + ["keep-after"]
                c2 = items[-1].get("class", [])
                if "keep-before" not in c2:
                    items[-1]["class"] = c2 + ["keep-before"]

    q_idx = 0
    for quiz in body_root.find_all("div", class_="quiz"):
        q_idx += 1
        qid = f"Q{m['num']}.{q_idx}"
        q_anchor = f"q-{m['id']}-{q_idx}"
        quiz["id"] = q_anchor

        qlabel = quiz.find(class_="qlabel")
        is_blank = "quiz-blank" in (quiz.get("class") or [])
        orig_lbl = qlabel.get_text(" ", strip=True) if qlabel else f"Self-check {q_idx}"
        if qlabel:
            qlabel.clear()
            id_span = soup.new_tag("span")
            id_span["class"] = ["qid"]
            id_span.string = qid
            txt_span = soup.new_tag("span")
            txt_span.string = orig_lbl
            qlabel.append(id_span)
            qlabel.append(txt_span)

        why_el = quiz.find(class_="why")
        why_nodes = [c.extract() for c in list(why_el.contents)] if why_el else []
        if why_el:
            why_el.decompose()

        answer_badge = ""
        if is_blank:
            ans_val = quiz.get("data-ans", "").strip()
            tol_val = quiz.get("data-tol", "").strip()
            answer_badge = f"{ans_val} (± {tol_val})" if (tol_val and tol_val != "0") else ans_val
            bwrap = quiz.find(class_="blank-wrap")
            if bwrap:
                bwrap.decompose()
            for attr in ("data-ans", "data-tol"):
                if quiz.has_attr(attr):
                    del quiz[attr]
        else:
            opts_ul = quiz.find("ul", class_="opts")
            correct_letters = []
            if opts_ul:
                for opt_i, li in enumerate(opts_ul.find_all("li", recursive=False)):
                    letter = chr(65 + opt_i)
                    if li.has_attr("data-ok"):
                        correct_letters.append(letter)
                        del li["data-ok"]
                    body_span = soup.new_tag("span")
                    body_span["class"] = ["opt-body"]
                    for child in list(li.contents):
                        body_span.append(child.extract())
                    key_span = soup.new_tag("span")
                    key_span["class"] = ["opt-box"]
                    key_span.string = letter
                    li.append(key_span)
                    li.append(body_span)
            answer_badge = ", ".join(correct_letters) if correct_letters else ""

        # Place answer + worked explanation directly after the question
        ans_box = soup.new_tag("div")
        ans_box["class"] = ["quiz-ans"]
        if answer_badge:
            ans_tag = soup.new_tag("span")
            ans_tag["class"] = ["qa-tag"]
            ans_tag.string = f"Answer: {answer_badge}"
            ans_box.append(ans_tag)
        if why_nodes:
            why_wrap = soup.new_tag("div")
            why_wrap["class"] = ["qa-why"]
            for node in why_nodes:
                why_wrap.append(node)
            ans_box.append(why_wrap)
        quiz.append(ans_box)

    answers: list[dict[str, str]] = []

    for wrap in body_root.find_all("div", class_="tbl-wrap"):
        wrap.unwrap()
    for tbl in body_root.find_all("table"):
        first_row = tbl.find("tr")
        cols = len(first_row.find_all(["th", "td"])) if first_row else 0
        cls = tbl.get("class", [])
        if "tbl" not in cls:
            cls.append("tbl")
        if cols >= 5 and "tbl-wide" not in cls:
            cls.append("tbl-wide")
        if cols >= 6 and "tbl-xwide" not in cls:
            cls.append("tbl-xwide")
        tbody = tbl.find("tbody")
        tbody_rows = tbody.find_all("tr", recursive=False) if tbody else tbl.find_all("tr", recursive=False)
        if not tbl.find_parent(class_="blk") and len(tbody_rows) <= 5 and _visible_len(tbl) < 900:
            if "keep-together" not in cls:
                cls.append("keep-together")
        tbl["class"] = cls

    # Keep short <pre> blocks intact, allow tall ones (>14 lines) to flow cleanly
    for pre in body_root.find_all("pre"):
        if len(pre.get_text().splitlines()) <= 14:
            cls = pre.get("class", [])
            if "keep-together" not in cls:
                pre["class"] = cls + ["keep-together"]

    # Prevent orphan standalone <p><strong>Subhead</strong></p> or colon/short intro <p> before list/table/code/math
    for p in body_root.find_all("p"):
        txt = p.get_text(" ", strip=True)
        if not txt:
            continue
        non_ws = [c for c in p.contents if not (isinstance(c, str) and not c.strip())]
        is_bold_subhead = len(non_ws) == 1 and getattr(non_ws[0], "name", None) == "strong" and len(txt) < 110
        nxt_tag = p.find_next_sibling()
        nxt_raw = p.next_sibling
        while isinstance(nxt_raw, str) and not nxt_raw.strip():
            nxt_raw = nxt_raw.next_sibling
        next_is_display_math = isinstance(nxt_raw, str) and nxt_raw.lstrip().startswith(r"\[")
        is_colon_intro = txt.endswith(":") and len(txt) < 360 and (
            next_is_display_math or (nxt_tag is not None and nxt_tag.name in ("ul", "ol", "table", "pre"))
        )
        prev_tag = p.find_previous_sibling()
        is_head_intro = (
            prev_tag is not None
            and prev_tag.name in ("h3", "h4")
            and len(txt) < 240
            and nxt_tag is not None
            and nxt_tag.name in ("ul", "ol", "table", "pre")
        )
        if is_bold_subhead or is_colon_intro or is_head_intro:
            cls = p.get("class", [])
            if "keep-after" not in cls:
                p["class"] = cls + ["keep-after"]

    return {
        "id": m["id"],
        "part": m["part"],
        "num": m["num"],
        "label": chapter_label(m),
        "title": m["title"],
        "minutes": m["minutes"],
        "tags": m["tags"],
        "sections": sections,
        "quiz_count": q_idx,
        "answers": answers,
        "body_html": body_root.decode_contents(),
    }


# ---------------------------------------------------------------------------
# Pure-White ct-node Sleek Editorial Stylesheet
# ---------------------------------------------------------------------------

def build_css() -> str:
    return r"""
@font-face {
  font-family: "Inter";
  font-style: normal;
  font-weight: 100 900;
  src: url("assets/fonts/inter/inter-latin-wght-normal.woff2") format("woff2");
  unicode-range: U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD;
}
@font-face {
  font-family: "Inter";
  font-style: normal;
  font-weight: 100 900;
  src: url("assets/fonts/inter/inter-latin-ext-wght-normal.woff2") format("woff2");
  unicode-range: U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF;
}

@page {
  size: 210mm 280mm;
  margin: 17mm 11mm 17mm 11mm;
}
@page cover {
  size: 210mm 280mm;
  margin: 0;
}
@page part {
  size: 210mm 280mm;
  margin: 17mm 11mm 17mm 11mm;
}

/* Exact ct-node light-theme tokens calibrated for physical 16-level e-ink & white paper */
:root {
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
  --negative: #a32e27;
  --math: #433c54;
  --math-soft: #e2e0e8;
  --def: #1e3a57;
  --def-soft: #dce2e9;

  --font-sans: "DM Sans", "Inter", "Segoe UI", "Microsoft YaHei UI", "Noto Sans SC", -apple-system, sans-serif;
  --font-mono: "IBM Plex Mono", "Cascadia Mono", Consolas, ui-monospace, monospace;
}

*, *::before, *::after { box-sizing: border-box; }

html, body {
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
}

p, li {
  orphans: 3;
  widows: 3;
  text-align: left;
  overflow-wrap: break-word;
  word-break: normal;
}

a { color: inherit; text-decoration: none; }

h1, h2, h3, h4, h5 {
  font-family: var(--font-sans);
  font-weight: 550;
  color: var(--fg);
  break-after: avoid;
  page-break-after: avoid;
  margin: 0;
}

code, pre, .mono { font-family: var(--font-mono); }

/* ================= COVER PAGE (Ultra-Minimal Pure White Monograph) ================= */
.cover-page {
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
}
.cover-accent-rule {
  width: 24mm;
  height: 2px;
  background: var(--accent);
  margin-bottom: 8mm;
}
.cover-title {
  margin: 0;
  font-size: 52pt;
  font-weight: 500;
  line-height: 1.02;
  letter-spacing: -2.4px;
  color: var(--fg);
}
.cover-title .amp {
  color: var(--accent);
  font-weight: 400;
}
.cover-art-wrap {
  margin-top: auto;
  margin-bottom: 18mm;
}
.cover-mark {
  font-family: var(--font-mono);
  font-size: 8.5pt;
  letter-spacing: 0.14em;
  color: var(--fg-3);
}

/* ================= FRONT MATTER ================= */
.front-page { break-before: page; }
.fm-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  padding-bottom: 3.5mm;
  border-bottom: 1px solid var(--line);
  margin-bottom: 5.5mm;
}
.fm-title {
  font-size: 18pt;
  font-weight: 550;
  letter-spacing: -0.6px;
  color: var(--fg);
}
.fm-tag {
  font-family: var(--font-mono);
  font-size: 7.8pt;
  color: var(--fg-3);
}
.fm-sub {
  font-size: 9.4pt;
  color: var(--fg-2);
  margin: 0 0 6mm;
  line-height: 1.62;
}
.fm-h {
  font-size: 9pt;
  font-weight: 550;
  color: var(--fg);
  padding-bottom: 1.8mm;
  border-bottom: 1px solid var(--line);
  margin: 6.5mm 0 3.5mm;
  display: flex;
  align-items: baseline;
  justify-content: space-between;
}
.fm-h span {
  font-family: var(--font-mono);
  font-size: 7.4pt;
  font-weight: 400;
  color: var(--fg-3);
}

/* Borderless hairline legend grid */
.legend-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 3mm 10mm;
  margin: 2mm 0 5mm;
}
.legend-item {
  padding: 2.2mm 0 2.6mm 3.5mm;
  border-left: 2px solid var(--line-2);
  border-bottom: 1px solid var(--line);
  font-size: 8.5pt;
  line-height: 1.48;
  color: var(--fg-2);
}
.legend-item b {
  display: block;
  font-size: 8.6pt;
  font-weight: 600;
  margin-bottom: 0.8mm;
  color: var(--fg);
}
.legend-item.l-tip { border-left-color: var(--positive); }
.legend-item.l-tip b { color: var(--positive); }
.legend-item.l-q { border-left-color: var(--warning); }
.legend-item.l-q b { color: var(--warning); }
.legend-item.l-m { border-left-color: var(--math); }
.legend-item.l-m b { color: var(--math); }
.legend-item.l-warn { border-left-color: var(--rust); }
.legend-item.l-warn b { color: var(--rust); }
.legend-item.l-dd { border-left-color: var(--accent); }
.legend-item.l-dd b { color: var(--accent); }
.legend-item.l-qz { border-left-color: var(--fg); }

.colophon {
  margin-top: 9mm;
  padding-top: 3.5mm;
  border-top: 1px solid var(--line);
  font-size: 8pt;
  color: var(--fg-3);
  line-height: 1.62;
}
.colophon strong { color: var(--fg-2); font-weight: 550; }

/* ================= TABLE OF CONTENTS (Sleek Hairline Index) ================= */
.toc-page { break-before: page; }
.toc-part {
  margin: 4mm 0 2mm;
  break-inside: avoid;
}
.toc-part-head {
  display: flex;
  align-items: baseline;
  gap: 7pt;
  padding: 1.8mm 0 1.4mm;
  border-bottom: 1px solid var(--line-2);
  font-size: 8.8pt;
  color: var(--fg);
}
.toc-part-head .tp-code {
  font-family: var(--font-mono);
  font-size: 7.8pt;
  font-weight: 500;
  color: var(--accent);
}
.toc-part-head .tp-title {
  font-weight: 550;
  letter-spacing: -0.2px;
  color: var(--fg);
}
.toc-part-head .tp-pg {
  margin-left: auto;
  font-family: var(--font-mono);
  font-size: 8pt;
  color: var(--fg-3);
  font-variant-numeric: tabular-nums;
}
.toc-row {
  display: flex;
  align-items: baseline;
  gap: 6pt;
  padding: 1.4mm 0;
  border-bottom: 1px solid var(--line);
  font-size: 8.9pt;
  color: var(--fg);
}
.toc-num {
  width: 22pt;
  flex: none;
  font-family: var(--font-mono);
  font-size: 8pt;
  font-weight: 500;
  color: var(--accent);
  font-variant-numeric: tabular-nums;
}
.toc-name { font-weight: 450; color: var(--fg); }
.toc-meta {
  font-family: var(--font-mono);
  font-size: 7.3pt;
  color: var(--fg-3);
  margin-left: 4pt;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.toc-dots { flex: 1; min-width: 8pt; }
.toc-pg {
  flex: none;
  font-family: var(--font-mono);
  font-size: 8.3pt;
  font-weight: 500;
  color: var(--fg);
  min-width: 20pt;
  text-align: right;
  font-variant-numeric: tabular-nums;
}

/* ================= PART DIVIDER (Airy Pure White) ================= */
.part-divider {
  page: part;
  break-before: page;
  break-after: page;
  min-height: 242mm;
  display: flex;
  flex-direction: column;
  justify-content: center;
  padding: 0 2mm;
}
.pd-kicker {
  display: inline-block;
  align-self: flex-start;
  font-family: var(--font-mono);
  font-size: 8.8pt;
  font-weight: 500;
  color: var(--accent);
  padding-bottom: 2.5pt;
  border-bottom: 2px solid var(--accent);
  margin-bottom: 5mm;
}
.pd-title {
  font-size: 28pt;
  font-weight: 500;
  line-height: 1.1;
  letter-spacing: -1px;
  color: var(--fg);
  margin: 0 0 4.5mm;
}
.pd-desc {
  font-size: 10.6pt;
  line-height: 1.62;
  color: var(--fg-2);
  max-width: 142mm;
  margin: 0 0 11mm;
}
.pd-list {
  list-style: none;
  margin: 0;
  padding: 0;
  border-top: 1px solid var(--line-2);
}
.pd-list li {
  display: flex;
  align-items: baseline;
  gap: 10pt;
  padding: 2.8mm 0;
  border-bottom: 1px solid var(--line);
  font-size: 9.5pt;
}
.pd-list .pdl-num {
  width: 26pt;
  font-family: var(--font-mono);
  font-weight: 500;
  color: var(--accent);
  font-size: 8.6pt;
  flex: none;
}
.pd-list .pdl-ttl {
  font-weight: 500;
  color: var(--fg);
  flex: 1;
}
.pd-list .pdl-meta {
  font-family: var(--font-mono);
  font-size: 7.8pt;
  color: var(--fg-3);
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}

/* ================= CHAPTER / MODULE ================= */
.chapter { break-before: page; }
.ch-head {
  padding-bottom: 4mm;
  border-bottom: 1px solid var(--line-2);
  margin-bottom: 4.5mm;
}
.ch-kicker {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8pt;
  margin-bottom: 2.8mm;
}
.ch-num-tab {
  font-family: var(--font-mono);
  font-size: 8pt;
  font-weight: 500;
  color: var(--fg);
  padding-bottom: 2pt;
  border-bottom: 2px solid var(--accent);
}
.ch-part-tag {
  font-family: var(--font-mono);
  font-size: 7.6pt;
  color: var(--fg-3);
}
.ch-head h2 {
  font-size: 23pt;
  font-weight: 550;
  line-height: 1.14;
  letter-spacing: -0.8px;
  color: var(--fg);
  margin: 0;
}
.ch-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 3pt 12pt;
  font-family: var(--font-mono);
  font-size: 7.6pt;
  color: var(--fg-3);
  font-variant-numeric: tabular-nums;
}
.ch-meta .ch-tag { color: var(--accent); }

/* Borderless hairline chapter outline */
.ch-outline {
  margin: 0 0 5.5mm;
  padding: 2.8mm 0 3.2mm;
  border-bottom: 1px solid var(--line);
  break-inside: avoid;
}
.ch-outline-lbl {
  font-family: var(--font-mono);
  font-size: 7.2pt;
  color: var(--fg-3);
  margin-bottom: 2mm;
}
.ch-outline ul {
  margin: 0;
  padding-left: 0;
  list-style: none;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1.3mm 16pt;
  font-size: 8.8pt;
  line-height: 1.42;
  color: var(--fg-2);
}
.ch-outline li { margin: 0; }

/* Body prose */
.ch-body h3 {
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
}
.ch-body > h3:first-child { margin-top: 2mm; padding-top: 0; border-top: 0; }
.ch-body h4 {
  font-size: 11.4pt;
  font-weight: 600;
  margin: 5mm 0 2mm;
  color: var(--fg);
  break-after: avoid;
  page-break-after: avoid;
}
.ch-body p {
  margin: 2.7mm 0;
  font-size: 11pt;
  line-height: 1.58;
  color: var(--fg);
}
.ch-body ul, .ch-body ol { margin: 2.4mm 0; padding-left: 16pt; }
.ch-body li {
  font-size: 10.8pt;
  line-height: 1.54;
  margin: 1.3mm 0;
  color: var(--fg);
}
.ch-body li::marker { color: var(--fg-3); }
.ch-body strong { font-weight: 600; color: var(--fg); }
.ch-body em { font-style: italic; color: var(--fg-2); }
.ch-body hr { border: 0; border-top: 1px solid var(--line); margin: 5.5mm 0; }

.lead {
  font-size: 11.6pt !important;
  line-height: 1.6 !important;
  color: var(--fg-2) !important;
  padding: 2mm 0 2.4mm 4mm;
  border-left: 2px solid var(--accent);
  margin: 0 0 4.8mm !important;
}

.bridge {
  margin: 4.2mm 0 !important;
  padding: 2.8mm 4mm;
  background: var(--surface);
  border: 0.6pt solid var(--line);
  border-left: 2.5px solid var(--line-2);
  font-size: 10.1pt !important;
  line-height: 1.54 !important;
  color: var(--fg-2) !important;
  break-after: avoid;
  page-break-after: avoid;
}

/* Crisp e-ink-calibrated callout blocks (.blk): left accent + distinct soft gray fill + subtle hairline border */
.blk {
  margin: 4.2mm 0;
  padding: 2.8mm 3.8mm 3mm 4mm;
  background: var(--surface);
  border: 0.6pt solid var(--line);
  border-left: 2.5px solid var(--line-2);
}
.blk > h4 {
  margin: 0 0 1.8mm !important;
  display: block;
  font-family: var(--font-sans);
  font-size: 9.8pt !important;
  font-weight: 600;
  letter-spacing: -0.1px;
  color: var(--fg);
  break-after: avoid;
  page-break-after: avoid;
}
.blk > h4 .ic { font-size: 9pt; opacity: 0.85; margin-right: 5pt; }
.blk > table:has(+ p:last-child) { break-after: avoid; page-break-after: avoid; }
.blk p + .katex-block-wrap { break-before: avoid; page-break-before: avoid; }
.blk p { font-size: 10.3pt; line-height: 1.55; margin: 1.8mm 0; color: var(--fg); orphans: 3; widows: 3; }
.blk li { font-size: 10.2pt; line-height: 1.52; orphans: 3; widows: 3; break-inside: avoid; page-break-inside: avoid; }
.blk > :last-child { margin-bottom: 0; }
.blk .tbl thead th { background: transparent; }

.blk-tip { border-left-color: var(--positive); background: var(--positive-soft); }
.blk-tip > h4 { color: var(--positive); }
.blk-q { border-left-color: var(--warning); background: var(--warning-soft); }
.blk-q > h4 { color: var(--warning); }
.blk-m { border-left-color: var(--math); background: var(--math-soft); }
.blk-m > h4 { color: var(--math); }
.blk-warn { border-left-color: var(--rust); background: var(--rust-soft); }
.blk-warn > h4 { color: var(--rust); }
.blk-lab { border-left-color: var(--accent); background: var(--accent-soft); }
.blk-lab > h4 { color: var(--accent); }
.blk-eco { border-left-color: var(--math); background: var(--math-soft); }
.blk-eco > h4 { color: var(--math); }
.blk-def {
  border-top: 1px solid var(--line-2);
  border-bottom: 1px solid var(--line-2);
  border-left: 2.5px solid var(--def);
  background: var(--def-soft);
}
.blk-def > h4 {
  color: var(--def);
  font-family: var(--font-mono);
  font-size: 8.2pt !important;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.blk-def p { font-size: 9.8pt; line-height: 1.5; margin: 1.4mm 0; color: var(--fg-2); }
.blk-def p strong { color: var(--fg); font-weight: 600; }
.blk-def .kv { margin: 1.5mm 0 0; padding: 0; border: 0; }
.blk-def .kv dt { color: var(--fg); font-family: var(--font-sans); font-size: 9.8pt; font-weight: 600; }
.blk-def .kv dd { font-size: 9.8pt; line-height: 1.48; color: var(--fg-2); }

.keep-together { break-inside: avoid; page-break-inside: avoid; }
.keep-after { break-after: avoid; page-break-after: avoid; }
.keep-before { break-before: avoid; page-break-before: avoid; }
.k-keep { white-space: nowrap; }

/* Deep-dive sidebars (expanded .acc blocks) — sleek hairline style, zero heavy border */
.deep-dive {
  margin: 4.5mm 0;
  padding: 2.6mm 0 2.8mm 4mm;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  border-left: 2px solid var(--accent);
  background: #ffffff;
}
.dd-head {
  display: flex;
  align-items: baseline;
  gap: 7pt;
  margin-bottom: 1.8mm;
  break-after: avoid;
}
.dd-badge {
  font-family: var(--font-mono);
  font-size: 6.9pt;
  font-weight: 500;
  color: var(--accent);
  letter-spacing: 0.04em;
  text-transform: uppercase;
  flex: none;
}
.dd-title {
  font-size: 10.2pt;
  font-weight: 600;
  color: var(--fg);
}
.dd-body p { font-size: 10.2pt; line-height: 1.54; margin: 1.6mm 0; color: var(--fg-2); orphans: 3; widows: 3; }
.dd-body li { font-size: 10pt; line-height: 1.5; color: var(--fg-2); orphans: 3; widows: 3; }
.dd-body > :first-child { margin-top: 0; break-after: avoid; }
.dd-body > :last-child { margin-bottom: 0; }

/* Code & inline terms */
pre {
  background: var(--surface);
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  padding: 2.8mm 3.4mm;
  font-size: 7.3pt;
  line-height: 1.48;
  margin: 3.5mm 0;
  white-space: pre-wrap;
  overflow-wrap: break-word;
}
pre code { background: none; padding: 0; font-size: inherit; }
code {
  font-size: 9.2pt;
  background: var(--surface);
  padding: 0.5pt 1.6pt;
  color: var(--fg);
}
.blk code, .bridge code, .quiz-ans code {
  background: #ffffff;
  border: 0.4pt solid var(--line);
}
.cm { color: var(--fg-3); font-style: italic; }
.kw { color: var(--accent); font-weight: 500; }
.st { color: var(--positive); }
.t { font-weight: 600; color: var(--def); }

/* Math (KaTeX) */
.katex { font-size: 1.03em; break-inside: avoid; page-break-inside: avoid; }
.katex-block-wrap {
  margin: 3mm 0;
  padding-bottom: 1.5mm;
  text-align: center;
  overflow: visible;
  break-inside: avoid;
}
.katex-display { margin: 0 !important; overflow: visible !important; }
.katex-display > .katex { font-size: 1.01em; white-space: normal; }

/* Sleek ct-node Tables (pure white, hairline dividers, muted mono-style header, tabular numerals) */
.tbl {
  width: 100%;
  border-collapse: collapse;
  margin: 4.5mm 0;
  font-size: 9.3pt;
  line-height: 1.44;
  font-variant-numeric: tabular-nums;
}
.tbl thead { display: table-header-group; }
.tbl tr { break-inside: avoid; page-break-inside: avoid; }
.tbl tbody tr:first-child { break-after: avoid; page-break-after: avoid; }
.tbl th, .tbl td {
  padding: 2.1mm 2.5mm;
  text-align: left;
  vertical-align: top;
  border-bottom: 1px solid var(--line);
  overflow-wrap: break-word;
}
.tbl thead th {
  border-top: 1px solid var(--line-2);
  border-bottom: 1px solid var(--line-2);
  font-size: 8.2pt;
  font-weight: 500;
  color: var(--fg-3);
  background: #ffffff;
}
.tbl tbody tr:last-child td { border-bottom: 1px solid var(--line-2); }
.tbl.small { font-size: 8.8pt; }
.tbl.tbl-wide { font-size: 8.2pt; }
.tbl.tbl-wide th, .tbl.tbl-wide td { padding: 1.6mm 1.8mm; }
.tbl.tbl-xwide { font-size: 7.4pt; }
.tbl.tbl-xwide th, .tbl.tbl-xwide td { padding: 1.3mm 1.4mm; }
.tbl td code { font-size: 8pt; }

/* Flow diagrams, cards, grids, kv */
.flow {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4.5pt;
  margin: 4mm 0;
  padding: 2.5mm 0;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  font-size: 8pt;
  break-inside: avoid;
}
.flow .nd {
  background: #ffffff;
  border: 1px solid var(--line-2);
  padding: 2pt 6pt;
  color: var(--fg);
  font-weight: 500;
}
.flow .nd.hi {
  background: var(--fg);
  border-color: var(--fg);
  color: #ffffff;
}
.flow .ar { color: var(--accent); font-family: var(--font-mono); }
.flow .col { display: flex; flex-direction: column; gap: 3pt; }

.grid2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 3.5mm 8mm;
  margin: 4mm 0;
  break-inside: avoid;
}
.card {
  background: #ffffff;
  border-top: 1px solid var(--line-2);
  border-bottom: 1px solid var(--line);
  padding: 2.5mm 0;
  break-inside: avoid;
}
.card h5 {
  font-size: 8.6pt;
  font-weight: 600;
  color: var(--fg);
  margin: 0 0 1.6mm;
}
.card p { font-size: 8.6pt; line-height: 1.48; margin: 1.2mm 0; color: var(--fg-2); }
.kv {
  display: grid;
  grid-template-columns: minmax(110pt, 30%) 1fr;
  gap: 1.8mm 12pt;
  font-size: 8.8pt;
  margin: 3.5mm 0;
  padding: 2mm 0;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
}
.kv dt { font-family: var(--font-mono); font-size: 7.7pt; color: var(--fg-3); padding-top: 1pt; overflow-wrap: break-word; white-space: normal; }
.kv dd { margin: 0; font-size: 8.8pt; color: var(--fg); min-width: 0; overflow-wrap: break-word; }
ul.srcs {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1.4mm 14pt;
  font-size: 8.1pt;
  padding-left: 14pt;
  color: var(--fg-2);
}

/* ================= SLEEK FIGURE PLATES (.viz-plate) ================= */
.viz-plate {
  margin: 5mm 0;
  padding: 3.5mm 0 3.8mm;
  border-top: 1px solid var(--line-2);
  border-bottom: 1px solid var(--line-2);
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
}
.vp-head {
  padding-bottom: 2.5mm;
  border-bottom: 1px solid var(--line);
  margin-bottom: 3mm;
}
.vp-head-top {
  display: flex;
  align-items: baseline;
  gap: 7pt;
}
.vp-fig {
  font-family: var(--font-mono);
  font-size: 7.5pt;
  font-weight: 500;
  color: var(--accent);
  white-space: nowrap;
  flex: none;
}
.vp-title {
  font-size: 9.4pt;
  font-weight: 550;
  letter-spacing: -0.2px;
  color: var(--fg);
}
.vp-meta {
  margin-left: auto;
  font-family: var(--font-mono);
  font-size: 7.4pt;
  color: var(--fg-3);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  flex: none;
}
.vp-sub {
  display: block;
  font-size: 7.8pt;
  color: var(--fg-3);
  margin-top: 1.2mm;
  line-height: 1.44;
}
.vp-body { padding: 0; }
.vp-grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5mm; }
.vp-grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6mm; }
.vp-col-head {
  font-family: var(--font-mono);
  font-size: 7.6pt;
  font-weight: 500;
  color: var(--fg);
  margin-bottom: 2.4mm;
  padding-bottom: 1.2mm;
  border-bottom: 1px solid var(--line);
}
.vp-bars { display: flex; flex-direction: column; gap: 2.2mm; }
.vp-bar-row {
  display: grid;
  grid-template-columns: 38pt 1fr 27pt;
  align-items: center;
  gap: 5pt;
  font-size: 7.5pt;
  font-variant-numeric: tabular-nums;
}
.vp-tok { font-family: var(--font-mono); color: var(--fg); font-weight: 500; }
/* Ultra-sleek 2.5pt ct-node horizontal meter track */
.vp-track { height: 3pt; background: var(--line); overflow: hidden; }
.vp-fill { height: 100%; background: var(--series-green); }
.vp-bar-row.cut .vp-fill { background: var(--line-2); }
.vp-bar-row.cut .vp-tok, .vp-bar-row.cut .vp-pct { color: var(--fg-3); }
.vp-pct { font-family: var(--font-mono); font-size: 7.2pt; text-align: right; color: var(--fg); }
.vp-mini-stats {
  margin-top: 2.6mm;
  padding-top: 1.8mm;
  border-top: 1px solid var(--line);
  display: flex;
  justify-content: space-between;
  font-family: var(--font-mono);
  font-size: 7pt;
  color: var(--fg-3);
  font-variant-numeric: tabular-nums;
}
.vp-mini-stats b { color: var(--fg); font-weight: 500; }

.vp-mat {
  width: 100%;
  border-collapse: collapse;
  font-family: var(--font-mono);
  font-size: 7.6pt;
  font-variant-numeric: tabular-nums;
}
.vp-mat th { font-weight: 500; color: var(--fg-3); padding: 2pt 3pt; text-align: center; font-size: 7.1pt; }
.vp-mat th.vp-rq { text-align: right; padding-right: 5pt; color: var(--fg-2); }
.vp-mat td { text-align: center; padding: 3.5pt 2pt; border: 1px solid var(--line); }
.vp-mat td.vp-masked {
  color: var(--fg-3);
  background: repeating-linear-gradient(-45deg, transparent, transparent 2.5pt, var(--surface) 2.5pt, var(--surface) 5pt);
}
.vp-mat tr.vp-row-hi td { border-color: var(--line-2); }
.vp-mat tr.vp-row-hi th.vp-rq { color: var(--accent); font-weight: 600; }
.vp-cap { font-size: 7.6pt !important; color: var(--fg-2) !important; margin: 2.2mm 0 0 !important; line-height: 1.44 !important; }

.vp-vram-list { display: flex; flex-direction: column; gap: 3.8mm; }
.vp-vram-row { padding-bottom: 3mm; border-bottom: 1px solid var(--line); }
.vp-vram-row:last-child { padding-bottom: 0; border-bottom: 0; }
.vp-vram-top { display: flex; justify-content: space-between; align-items: baseline; font-size: 8.2pt; margin-bottom: 1.8mm; }
.vp-vram-lbl { font-weight: 550; color: var(--fg); }
.vp-vram-tot { font-family: var(--font-mono); font-weight: 500; color: var(--fg); font-variant-numeric: tabular-nums; }
.vp-stack { display: flex; height: 5.5pt; width: 100%; background: var(--line); gap: 1px; overflow: hidden; }
.vp-seg { height: 100%; }
.vp-leg-row { display: flex; flex-wrap: wrap; gap: 2pt 12pt; margin-top: 1.8mm; font-size: 7.4pt; color: var(--fg-2); font-variant-numeric: tabular-nums; }
.vp-leg { display: inline-flex; align-items: center; gap: 4pt; }
.vp-leg i { width: 5.5pt; height: 5.5pt; border-radius: 50%; display: inline-block; }
.vp-leg b { font-family: var(--font-mono); font-weight: 500; color: var(--fg); }
.vp-gpu-row { display: flex; gap: 14pt; margin-top: 1.6mm; font-family: var(--font-mono); font-size: 7.1pt; }
.vp-gpu.fit { color: var(--positive); }
.vp-gpu.oom { color: var(--fg-3); }
.vp-svg { display: block; width: 100%; height: auto; }

/* ================= PAPER QUIZZES (Sleek Borderless Hairline Style) ================= */
.quiz {
  margin: 3.8mm 0;
  padding: 2.5mm 0 2.2mm;
  border-top: 1px solid var(--line-2);
  border-bottom: 1px solid var(--line-2);
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
}
.quiz .qlabel {
  display: flex;
  align-items: baseline;
  gap: 7pt;
  font-family: var(--font-mono);
  font-size: 7.4pt;
  color: var(--fg-3);
  margin-bottom: 1.6mm;
}
.quiz .qlabel .qid {
  color: var(--accent);
  font-weight: 500;
  padding-bottom: 1.5pt;
  border-bottom: 1.5px solid var(--accent);
}
.quiz .q {
  font-size: 10.5pt !important;
  font-weight: 550;
  line-height: 1.48 !important;
  color: var(--fg);
  margin: 0 0 2.0mm !important;
}
.opts {
  list-style: none !important;
  margin: 0 !important;
  padding: 0 !important;
}
.opts li {
  display: flex;
  align-items: flex-start;
  gap: 7pt;
  padding: 1.35mm 0;
  border-top: 1px solid var(--line);
  font-size: 10.0pt !important;
  line-height: 1.46 !important;
  color: var(--fg-2);
  margin: 0 !important;
}
.opts li:last-child { border-bottom: 1px solid var(--line); }
.opt-body { flex: 1; min-width: 0; }
.opt-box {
  flex: none;
  width: 12.5pt;
  height: 12.5pt;
  margin-top: 1pt;
  border: 1px solid var(--line-2);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-family: var(--font-mono);
  font-size: 7.4pt;
  font-weight: 500;
  color: var(--fg);
  background: #ffffff;
}
.paper-blank {
  display: flex;
  align-items: baseline;
  gap: 8pt;
  margin: 2.4mm 0 1.2mm;
  font-family: var(--font-mono);
  font-size: 8.2pt;
  color: var(--fg-3);
}
.pb-lbl { white-space: nowrap; }
.pb-line { flex: 1; max-width: 72mm; border-bottom: 1px solid var(--fg); height: 11pt; }
.quiz-ans {
  margin-top: 2.2mm;
  padding: 2.0mm 3.2mm;
  background: var(--surface);
  border: 0.6pt solid var(--line);
  border-left: 2.5px solid var(--positive);
}
.qa-tag {
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 8.6pt;
  font-weight: 500;
  color: var(--positive);
  margin-bottom: 1.2mm;
}
.qa-why {
  font-size: 9.8pt;
  line-height: 1.54;
  color: var(--fg-2);
}
.qa-why p { margin: 1mm 0; font-size: inherit; }
"""


def build_cover_html(num_mods: int, total_quizzes: int, total_tables: int, total_deep_dives: int, total_eqs: int) -> str:
    bayer_svg = build_bayer_cover_svg()
    return f"""
<section class="cover-page" id="cover">
  <div>
    <div class="cover-accent-rule"></div>
    <h1 class="cover-title">LLM Foundations<br/><span class="amp">&amp;</span> Frontier Theory</h1>
  </div>
  <div class="cover-art-wrap">{bayer_svg}</div>
  <div class="cover-mark">CFX</div>
</section>
"""


def build_toc_html(modules: list[dict[str, Any]], page_map: dict[str, str]) -> str:
    rows = []
    by_part: dict[int, list[dict[str, Any]]] = {}
    for m in modules:
        by_part.setdefault(m["part"], []).append(m)

    for part_id, part_code, part_title in PARTS:
        pmods = by_part.get(part_id, [])
        if not pmods:
            continue
        part_anchor = f"part-{part_id}"
        part_pg = page_map.get(part_anchor, "000")
        rows.append('<div class="toc-part">')
        rows.append(
            f'<a class="toc-part-head" href="#{part_anchor}">'
            f'<span class="tp-code">{html.escape(part_code)}</span>'
            f'<span class="tp-title">{html.escape(part_title)}</span>'
            f'<span class="tp-pg">{part_pg}</span>'
            f'</a>'
        )
        for m in pmods:
            pg = page_map.get(m["id"], "000")
            rows.append(
                f'<a class="toc-row" href="#{m["id"]}">'
                f'<span class="toc-num">{html.escape(m["num"])}</span>'
                f'<span class="toc-name">{html.escape(m["title"])}</span>'
                f'<span class="toc-dots"></span>'
                f'<span class="toc-pg">{pg}</span>'
                f'</a>'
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


def build_part_divider_html(part_id: int, pmods: list[dict[str, Any]]) -> str:
    _, part_code, part_title = PART_BY_ID[part_id]
    items = []
    for m in pmods:
        items.append(
            f'<li>'
            f'<span class="pdl-num">{html.escape(m["num"])}</span>'
            f'<span class="pdl-ttl">{html.escape(m["title"])}</span>'
            f'</li>'
        )
    return f"""
<section class="part-divider" id="part-{part_id}">
  <div class="pd-kicker">{html.escape(part_code)}</div>
  <h1 class="pd-title">{html.escape(part_title)}</h1>
  <ul class="pd-list">{"".join(items)}</ul>
</section>
"""


def build_chapter_html(m: dict[str, Any]) -> str:
    _, part_code, part_title = PART_BY_ID[m["part"]]
    outline_html = ""
    if len(m["sections"]) >= 2:
        sec_lis = "".join(
            f'<li><a href="#{s["id"]}">{s["title_html"]}</a></li>'
            for s in m["sections"]
        )
        outline_html = (
            f'<nav class="ch-outline">'
            f'<ul>{sec_lis}</ul>'
            f'</nav>'
        )

    return f"""
<article class="chapter" id="{m['id']}">
  <header class="ch-head">
    <div class="ch-kicker">
      <span class="ch-num-tab">{html.escape(m['label'])}</span>
      <span class="ch-part-tag">{html.escape(part_code)} · {html.escape(part_title)}</span>
    </div>
    <h2>{html.escape(m['title'])}</h2>
  </header>
  {outline_html}
  <div class="ch-body">
    {m['body_html']}
  </div>
</article>
"""


def build_answer_key_html(modules: list[dict[str, Any]]) -> str:
    sections = []
    for m in modules:
        if not m["answers"]:
            continue
        items = []
        for a in m["answers"]:
            items.append(
                f'<div class="ak-item" id="{a["anchor_id"]}">'
                f'<div class="ak-top">'
                f'<a class="ak-qid" href="#{a["q_anchor"]}">{html.escape(a["qid"])}</a>'
                f'<span class="ak-ans">{html.escape(a["answer"])}</span>'
                f'<span class="ak-qsum">{a["q_summary_html"]}</span>'
                f'</div>'
                f'<div class="ak-why">{a["why_html"]}</div>'
                f'</div>'
            )
        ak_heading = m["title"] if m["title"].startswith(m["label"]) else f'{m["label"]} · {m["title"]}'
        sections.append(
            f'<section class="ak-chapter" id="ak-mod-{m["id"]}">'
            f'<h2 class="ak-ch-head">'
            f'<span class="ak-ch-num">{html.escape(m["num"])}</span>'
            f'<span>{html.escape(ak_heading)}</span>'
            f'</h2>'
            f'{"".join(items)}'
            f'</section>'
        )

    return f"""
<article class="chapter" id="answer-key">
  <header class="ch-head">
    <div class="ch-kicker">
      <span class="ch-num-tab">Key</span>
    </div>
    <h2>Answer Key</h2>
  </header>
  <div class="ch-body">
    {"".join(sections)}
  </div>
</article>
"""


def build_full_html(
    modules: list[dict[str, Any]],
    page_map: dict[str, str],
    ak_page_str: str,
    total_eqs: int,
    include_probe: bool,
) -> str:
    total_quizzes = sum(m["quiz_count"] for m in modules)
    total_tables = sum(m["body_html"].count("<table") for m in modules)
    total_deep_dives = sum(m["body_html"].count('class="deep-dive') for m in modules)

    by_part: dict[int, list[dict[str, Any]]] = {}
    for m in modules:
        by_part.setdefault(m["part"], []).append(m)

    body_chunks = [
        build_cover_html(len(modules), total_quizzes, total_tables, total_deep_dives, total_eqs),
        build_toc_html(modules, page_map),
    ]
    for part_id, _, _ in PARTS:
        pmods = by_part.get(part_id, [])
        if not pmods:
            continue
        body_chunks.append(build_part_divider_html(part_id, pmods))
        for m in pmods:
            body_chunks.append(build_chapter_html(m))

    if include_probe:
        probe_links = [
            '<a href="#toc">toc</a>',
        ]
        for part_id, _, _ in PARTS:
            if part_id in by_part:
                probe_links.append(f'<a href="#part-{part_id}">part-{part_id}</a>')
        for m in modules:
            probe_links.append(f'<a href="#{m["id"]}">{m["id"]}</a>')
            for s in m["sections"]:
                probe_links.append(f'<a href="#{s["id"]}">{s["id"]}</a>')
        body_chunks.append(
            f'<section id="__probe" style="break-before:page;font-size:6pt;line-height:1.2">'
            f'{" ".join(probe_links)}</section>'
        )

    joined = "\n".join(body_chunks)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>LLM Foundations &amp; Frontier Theory</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,400;0,450;0,500;0,550;0,600;0,700;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap" />
<link rel="stylesheet" href="assets/katex/katex.min.css" />
<style>
{build_css()}
</style>
</head>
<body>
{joined}
</body>
</html>
"""


def render_html_to_pdf(browser: str, html_path: Path, pdf_path: Path) -> None:
    file_url = html_path.resolve().as_uri()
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
        file_url,
    ]
    proc = run_hidden(cmd)
    if proc.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(
            f"Headless browser print-to-pdf failed (code {proc.returncode}).\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )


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
    vals = [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"),
            (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    res = []
    for v, sym in vals:
        while n >= v:
            res.append(sym)
            n -= v
    return "".join(res)


def postprocess_pdf(
    in_pdf: Path,
    out_pdf: Path,
    modules: list[dict[str, Any]],
    anchor_pages: dict[str, int],
) -> dict[str, Any]:
    doc = pymupdf.open(str(in_pdf))
    total = len(doc)

    body_start = anchor_pages.get("part-0", anchor_pages.get(modules[0]["id"], 3))

    divider_pages = {0}
    for part_id, _, _ in PARTS:
        p = anchor_pages.get(f"part-{part_id}")
        if p is not None:
            divider_pages.add(p)

    chapter_spans: list[tuple[int, str]] = []
    for m in modules:
        p = anchor_pages.get(m["id"])
        if p is not None:
            hdr_title = m["title"] if m["title"].startswith(m["label"]) else f"{m['label']} · {m['title']}"
            chapter_spans.append((p, hdr_title))
    if "answer-key" in anchor_pages:
        chapter_spans.append((anchor_pages["answer-key"], "Answer Key"))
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
    for candidate in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.isfile(candidate):
            font_file = candidate
            break

    margin_x = 11.0 * 72.0 / 25.4
    header_y = 10.0 * 72.0 / 25.4
    rule_y = 12.6 * 72.0 / 25.4
    footer_offset = 8.0 * 72.0 / 25.4
    footer_rule_offset = 12.6 * 72.0 / 25.4
    measure_font = pymupdf.Font(fontfile=font_file) if font_file else pymupdf.Font("helv")

    # E-ink-calibrated ct-node light-theme RGB colors
    fg_muted = (0x52 / 255.0, 0x4D / 255.0, 0x47 / 255.0)
    fg_dark = (0x14 / 255.0, 0x14 / 255.0, 0x12 / 255.0)
    accent_rgb = (0x66 / 255.0, 0x49 / 255.0, 0x32 / 255.0)
    line_rgb = (0xC4 / 255.0, 0xBF / 255.0, 0xB7 / 255.0)
    anchor_rgb = (253 / 255.0, 253 / 255.0, 253 / 255.0)

    for pno in range(total):
        page = doc[pno]
        w = page.rect.width
        h = page.rect.height
        # Invisible full-page vector anchor (RGB 253 -> pure white on 16-level e-ink)
        # locks Kindle Scribe's YJ_Core PDF auto-cropper to exact 1.000x 1:1 page framing.
        page.draw_rect(
            pymupdf.Rect(1.0, 1.0, w - 1.0, h - 1.0),
            color=anchor_rgb,
            width=0.5,
        )
        if pno in divider_pages:
            continue
        footer_y = h - footer_offset
        footer_rule_y = h - footer_rule_offset
        m_left = margin_x
        m_right = margin_x

        hdr_right = active_header(pno)
        if len(hdr_right) > 58:
            hdr_right = hdr_right[:55].rstrip() + "…"

        is_opener = pno in chapter_start_pages or pno == anchor_pages.get("toc")

        fontname = "helv"
        if font_file:
            page.insert_font(fontname="ui", fontfile=font_file)
            fontname = "ui"

        if not is_opener:
            page.insert_text(
                pymupdf.Point(m_left, header_y),
                "LLM Foundations & Frontier Theory",
                fontsize=7.6,
                fontname=fontname,
                color=fg_muted,
            )
            hdr_w = measure_font.text_length(hdr_right, fontsize=7.6)
            page.insert_text(
                pymupdf.Point(w - m_right - hdr_w, header_y),
                hdr_right,
                fontsize=7.6,
                fontname=fontname,
                color=fg_dark,
            )
            page.draw_line(
                pymupdf.Point(m_left, rule_y),
                pymupdf.Point(w - m_right, rule_y),
                color=line_rgb,
                width=0.6,
            )

        pg_lbl = to_roman(pno) if pno < body_start else str(pno - body_start + 1)

        page.draw_line(
            pymupdf.Point(m_left, footer_rule_y),
            pymupdf.Point(w - m_right, footer_rule_y),
            color=line_rgb,
            width=0.5,
        )
        pg_w = measure_font.text_length(pg_lbl, fontsize=9.0)
        page.insert_text(
            pymupdf.Point(w - m_right - pg_w, footer_y),
            pg_lbl,
            fontsize=9.0,
            fontname=fontname,
            color=accent_rgb if pno >= body_start else fg_muted,
        )

    # Hierarchical PDF bookmarks
    toc = [[1, "Cover", 1]]
    if "toc" in anchor_pages:
        toc.append([1, "Contents", anchor_pages["toc"] + 1])

    by_part: dict[int, list[dict[str, Any]]] = {}
    for m in modules:
        by_part.setdefault(m["part"], []).append(m)

    for part_id, part_code, part_title in PARTS:
        pmods = by_part.get(part_id, [])
        if not pmods:
            continue
        p_page = anchor_pages.get(f"part-{part_id}", anchor_pages.get(pmods[0]["id"], body_start))
        toc.append([1, f"{part_code} · {part_title}", p_page + 1])
        for m in pmods:
            m_page = anchor_pages.get(m["id"], p_page)
            toc.append([2, f"{m['num']} · {m['title']}", m_page + 1])
            for s in m["sections"]:
                s_page = anchor_pages.get(s["id"], m_page)
                toc.append([3, s["title"], s_page + 1])

    if "answer-key" in anchor_pages:
        toc.append([1, "Answer Key", anchor_pages["answer-key"] + 1])
        for m in modules:
            if m["answers"]:
                ak_m_page = anchor_pages.get(f"ak-mod-{m['id']}", anchor_pages["answer-key"])
                toc.append([2, f"{m['num']} · {m['title']}", ak_m_page + 1])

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
            "title": "LLM Foundations & Frontier Theory",
            "author": "CFX Modelling",
            "subject": "LLM Foundations & Frontier Theory",
            "keywords": "LLM, Transformer, Attention, Pretraining, Scaling Laws, Alignment, Serving, MoE",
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


def main() -> None:
    print("[1/5] Loading all 27 English modules...")
    raw_modules = load_english_modules()
    modules = [transform_module(m) for m in raw_modules]
    total_q = sum(m["quiz_count"] for m in modules)
    print(f"      Loaded {len(modules)} modules with {total_q} inline self-check quizzes.")

    print("[2/5] Pre-rendering all KaTeX formulas via local assets/katex/katex.min.js...")
    delim = "\n<!--__MOD_SPLIT_9F3A__-->\n"
    blob_parts = []
    for m in modules:
        blob_parts.append(m["body_html"])
        for s in m["sections"]:
            blob_parts.append(s["title_html"])
        for a in m["answers"]:
            blob_parts.append(html.escape(a["q_summary"]))
            blob_parts.append(a["why_html"])
    rendered_blob, kstats = prerender_katex_html(delim.join(blob_parts))
    pieces = rendered_blob.split(delim)
    idx = 0
    for m in modules:
        m["body_html"] = glue_inline_katex_punct(pieces[idx])
        idx += 1
        for s in m["sections"]:
            s["title_html"] = pieces[idx]
            idx += 1
        for a in m["answers"]:
            a["q_summary_html"] = pieces[idx]
            idx += 1
            a["why_html"] = pieces[idx]
            idx += 1
    total_eqs = int(kstats.get("inlineCount", 0)) + int(kstats.get("displayCount", 0))
    print(
        f"      Rendered {kstats.get('inlineCount', 0)} inline + {kstats.get('displayCount', 0)} display equations "
        f"(total: {total_eqs}, errors: {kstats.get('errorCount', 0)})."
    )

    browser = find_browser()
    print(f"[3/5] Pass 1 headless render via {Path(browser).name} to measure exact page numbers...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="_pdfbuild_", dir=str(ROOT)))
    try:
        pass1_html = ROOT / "_tmp_book_pass1.html"
        pass2_html = ROOT / "_tmp_book_pass2.html"
        pass1_pdf = tmp_dir / "pass1.pdf"
        pass2_pdf = tmp_dir / "pass2.pdf"

        placeholder_map = {m["id"]: "000" for m in modules}
        for part_id, _, _ in PARTS:
            placeholder_map[f"part-{part_id}"] = "000"
        placeholder_map["answer-key"] = "000"

        html1 = build_full_html(modules, placeholder_map, "000", total_eqs, include_probe=True)
        pass1_html.write_text(html1, encoding="utf-8")

        render_html_to_pdf(browser, pass1_html, pass1_pdf)
        anchor_pages, p1_total = read_anchor_pages(pass1_pdf)
        body_start = anchor_pages.get("part-0", anchor_pages.get(modules[0]["id"], 3))
        print(
            f"      Pass 1 complete ({p1_total - 1} content pages, {len(anchor_pages)} anchors mapped, "
            f"body starts at PDF page {body_start + 1})."
        )

        real_map = {
            k: (str(pno - body_start + 1) if pno >= body_start else to_roman(max(1, pno)))
            for k, pno in anchor_pages.items()
        }
        ak_page_str = real_map.get("answer-key", "—")

        print("[4/5] Pass 2 headless render with exact verified TOC & Answer Key page numbers...")
        html2 = build_full_html(modules, real_map, ak_page_str, total_eqs, include_probe=False)
        pass2_html.write_text(html2, encoding="utf-8")
        render_html_to_pdf(browser, pass2_html, pass2_pdf)

        doc2 = pymupdf.open(str(pass2_pdf))
        p2_total = len(doc2)
        doc2.close()
        if p2_total != p1_total - 1:
            print(f"      Note: Pass 2 page count ({p2_total}) differed from Pass 1 ({p1_total - 1}); stabilizing...")
            html2_probe = build_full_html(modules, real_map, ak_page_str, total_eqs, include_probe=True)
            pass1_html.write_text(html2_probe, encoding="utf-8")
            render_html_to_pdf(browser, pass1_html, pass1_pdf)
            anchor_pages, p1_total = read_anchor_pages(pass1_pdf)
            body_start = anchor_pages.get("part-0", anchor_pages.get(modules[0]["id"], 3))
            real_map = {
                k: (str(pno - body_start + 1) if pno >= body_start else to_roman(max(1, pno)))
                for k, pno in anchor_pages.items()
            }
            ak_page_str = real_map.get("answer-key", "—")
            html2 = build_full_html(modules, real_map, ak_page_str, total_eqs, include_probe=False)
            pass2_html.write_text(html2, encoding="utf-8")
            render_html_to_pdf(browser, pass2_html, pass2_pdf)

        print("[5/5] Stamping running headers/footers, PDF bookmarks, and Page Labels...")
        info = postprocess_pdf(pass2_pdf, OUT_PDF, modules, anchor_pages)
        size_mb = OUT_PDF.stat().st_size / (1024 * 1024)
        print(
            f"DONE! Saved {OUT_PDF}\n"
            f"      Total PDF pages : {info['total_pages']} (Cover + {info['body_start_index'] - 1} front-matter + {info['arabic_pages']} body pages)\n"
            f"      PDF Bookmarks   : {info['bookmarks']}\n"
            f"      File size       : {size_mb:.2f} MB"
        )
    finally:
        for f in (ROOT / "_tmp_book_pass1.html", ROOT / "_tmp_book_pass2.html"):
            if f.exists():
                f.unlink()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
