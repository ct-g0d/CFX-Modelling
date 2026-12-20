"""Build a typeset, bookmarked PDF edition of *LLM Theory and Biography*.

Reads `book/chapters/ch01.md`..`ch23.md`, renders clean HTML/CSS + native MathML
through headless Chromium (hidden, no visible window), runs a two-pass build so
the printed Table of Contents carries exact page numbers with clickable links,
and finishes with PyMuPDF running headers, footers, metadata, and a 3-level
hierarchical PDF bookmark tree.
"""

from __future__ import annotations

import html
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

import markdown
import pymupdf


ROOT = pathlib.Path(__file__).resolve().parent
CHAPTERS_DIR = ROOT / "chapters"
OUTPUT_PDF = ROOT / "LLM_Theory_and_Biography.pdf"

CHROME_CANDIDATES = [
    pathlib.Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    pathlib.Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    pathlib.Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

# Exact MathML replacements for the 6 display equations in Chapter 2.
CH02_MATHML = {
    r"$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$": (
        '<math display="block" xmlns="http://www.w3.org/1998/Math/MathML">'
        "<mi mathvariant='normal'>Attention</mi><mo>(</mo><mi>Q</mi><mo>,</mo><mi>K</mi><mo>,</mo><mi>V</mi><mo>)</mo>"
        "<mo>=</mo><mi mathvariant='normal'>softmax</mi>"
        "<mrow><mo>(</mo><mfrac><mrow><mi>Q</mi><msup><mi>K</mi><mo>&#x22A4;</mo></msup></mrow>"
        "<msqrt><msub><mi>d</mi><mi>k</mi></msub></msqrt></mfrac><mo>)</mo></mrow><mi>V</mi>"
        "</math>"
    ),
    r"$$M_{ij} = \begin{cases} 0, & i \ge j \\ -\infty, & i < j \end{cases}, \qquad A = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)$$": (
        '<math display="block" xmlns="http://www.w3.org/1998/Math/MathML">'
        "<msub><mi>M</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><mo>=</mo>"
        "<mrow><mo>{</mo><mtable columnalign='left left'>"
        "<mtr><mtd><mn>0</mn><mo>,</mo></mtd><mtd><mi>i</mi><mo>&#x2265;</mo><mi>j</mi></mtd></mtr>"
        "<mtr><mtd><mo>&#x2212;</mo><mo>&#x221E;</mo><mo>,</mo></mtd><mtd><mi>i</mi><mo>&lt;</mo><mi>j</mi></mtd></mtr>"
        "</mtable></mrow><mo>,</mo><mspace width='2em'/>"
        "<mi>A</mi><mo>=</mo><mi mathvariant='normal'>softmax</mi>"
        "<mrow><mo>(</mo><mfrac><mrow><mi>Q</mi><msup><mi>K</mi><mo>&#x22A4;</mo></msup></mrow>"
        "<msqrt><msub><mi>d</mi><mi>k</mi></msub></msqrt></mfrac><mo>+</mo><mi>M</mi><mo>)</mo></mrow>"
        "</math>"
    ),
    r"$$R_{m,j} = \begin{bmatrix}\cos(m\theta_j) & -\sin(m\theta_j) \\ \sin(m\theta_j) & \cos(m\theta_j)\end{bmatrix}, \qquad \theta_j = b^{-2j/d_h}$$": (
        '<math display="block" xmlns="http://www.w3.org/1998/Math/MathML">'
        "<msub><mi>R</mi><mrow><mi>m</mi><mo>,</mo><mi>j</mi></mrow></msub><mo>=</mo>"
        "<mrow><mo>[</mo><mtable>"
        "<mtr><mtd><mi mathvariant='normal'>cos</mi><mo>(</mo><mi>m</mi><msub><mi>&#x03B8;</mi><mi>j</mi></msub><mo>)</mo></mtd>"
        "<mtd><mo>&#x2212;</mo><mi mathvariant='normal'>sin</mi><mo>(</mo><mi>m</mi><msub><mi>&#x03B8;</mi><mi>j</mi></msub><mo>)</mo></mtd></mtr>"
        "<mtr><mtd><mi mathvariant='normal'>sin</mi><mo>(</mo><mi>m</mi><msub><mi>&#x03B8;</mi><mi>j</mi></msub><mo>)</mo></mtd>"
        "<mtd><mi mathvariant='normal'>cos</mi><mo>(</mo><mi>m</mi><msub><mi>&#x03B8;</mi><mi>j</mi></msub><mo>)</mo></mtd></mtr>"
        "</mtable><mo>]</mo></mrow><mo>,</mo><mspace width='2em'/>"
        "<msub><mi>&#x03B8;</mi><mi>j</mi></msub><mo>=</mo>"
        "<msup><mi>b</mi><mrow><mo>&#x2212;</mo><mn>2</mn><mi>j</mi><mo>/</mo><msub><mi>d</mi><mi>h</mi></msub></mrow></msup>"
        "</math>"
    ),
    r"$$\langle R_m q, R_n k \rangle = q^\top R_{n - m} k$$": (
        '<math display="block" xmlns="http://www.w3.org/1998/Math/MathML">'
        "<mo>&#x27E8;</mo><msub><mi>R</mi><mi>m</mi></msub><mi>q</mi><mo>,</mo>"
        "<msub><mi>R</mi><mi>n</mi></msub><mi>k</mi><mo>&#x27E9;</mo>"
        "<mo>=</mo><msup><mi>q</mi><mo>&#x22A4;</mo></msup>"
        "<msub><mi>R</mi><mrow><mi>n</mi><mo>&#x2212;</mo><mi>m</mi></mrow></msub><mi>k</mi>"
        "</math>"
    ),
    r"$$u_l = x_l + \mathrm{MHA}\!\big(\mathrm{RMSNorm}_1(x_l)\big), \qquad x_{l+1} = u_l + \mathrm{SwiGLU}\!\big(\mathrm{RMSNorm}_2(u_l)\big)$$": (
        '<math display="block" xmlns="http://www.w3.org/1998/Math/MathML">'
        "<msub><mi>u</mi><mi>l</mi></msub><mo>=</mo><msub><mi>x</mi><mi>l</mi></msub><mo>+</mo>"
        "<mi mathvariant='normal'>MHA</mi><mo>(</mo><msub><mi mathvariant='normal'>RMSNorm</mi><mn>1</mn></msub>"
        "<mo>(</mo><msub><mi>x</mi><mi>l</mi></msub><mo>)</mo><mo>)</mo><mo>,</mo><mspace width='2em'/>"
        "<msub><mi>x</mi><mrow><mi>l</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo>"
        "<msub><mi>u</mi><mi>l</mi></msub><mo>+</mo>"
        "<mi mathvariant='normal'>SwiGLU</mi><mo>(</mo><msub><mi mathvariant='normal'>RMSNorm</mi><mn>2</mn></msub>"
        "<mo>(</mo><msub><mi>u</mi><mi>l</mi></msub><mo>)</mo><mo>)</mo>"
        "</math>"
    ),
    r"$$\mathrm{SwiGLU}(x) = \big(\mathrm{SiLU}(xW_{\text{gate}}) \odot (xW_{\text{up}})\big) W_{\text{down}}$$": (
        '<math display="block" xmlns="http://www.w3.org/1998/Math/MathML">'
        "<mi mathvariant='normal'>SwiGLU</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo>"
        "<mo>(</mo><mi mathvariant='normal'>SiLU</mi><mo>(</mo><mi>x</mi><msub><mi>W</mi><mtext>gate</mtext></msub><mo>)</mo>"
        "<mo>&#x2299;</mo><mo>(</mo><mi>x</mi><msub><mi>W</mi><mtext>up</mtext></msub><mo>)</mo><mo>)</mo>"
        "<msub><mi>W</mi><mtext>down</mtext></msub>"
        "</math>"
    ),
}


@dataclass
class SectionInfo:
    anchor: str
    title: str


@dataclass
class ChapterInfo:
    number: int
    part: int
    full_heading: str
    short_title: str
    anchor: str
    word_count: int
    body_html: str
    sections: list[SectionInfo] = field(default_factory=list)


def find_browser() -> pathlib.Path:
    for candidate in CHROME_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No Chromium/Edge executable found for headless PDF rendering.")


def render_inline_md(text: str) -> str:
    """Render inline backticks, bold, and italics without triggering block/list parsing."""
    # Escape HTML first, then convert inline code, bold, and italic spans cleanly.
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


def parse_chapter(num: int) -> ChapterInfo:
    path = CHAPTERS_DIR / f"ch{num:02d}.md"
    raw = path.read_text(encoding="utf-8").strip()
    word_count = len(re.findall(r"\b\w+\b", raw))
    lines = raw.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError(f"{path} missing leading H1 chapter heading.")

    full_heading = lines[0][2:].strip()
    short_title = re.sub(r"^Chapter\s+\d+:\s*", "", full_heading).strip()
    body_md = "\n".join(lines[1:]).strip()

    # Replace display LaTeX equations with clean native MathML wrapped in a display block.
    math_tokens: dict[str, str] = {}
    for idx, (latex, mathml) in enumerate(CH02_MATHML.items()):
        if latex in body_md:
            placeholder = f"MATHMLPLACEHOLDERTOKEN{idx}END"
            math_tokens[placeholder] = f'<div class="equation-block">{mathml}</div>'
            body_md = body_md.replace(latex, placeholder)

    if "$$" in body_md:
        raise ValueError(f"Unconverted display LaTeX found in {path}")

    # Collect H2 sections and inject unique anchors + flush-left HTML headings.
    sections: list[SectionInfo] = []
    sec_counter = 0
    processed_lines: list[str] = []
    for line in body_md.splitlines():
        if line.startswith("## "):
            sec_counter += 1
            sec_title = line[3:].strip()
            sec_anchor = f"ch-{num:02d}-s-{sec_counter}"
            sections.append(SectionInfo(anchor=sec_anchor, title=sec_title))
            m_num = re.match(r"^(\d+\.)\s+(.*)$", sec_title)
            if m_num:
                sec_html = f'<span class="sec-num">{html.escape(m_num.group(1))}</span> {render_inline_md(m_num.group(2))}'
            else:
                sec_html = render_inline_md(sec_title)
            processed_lines.append(f'<h2 id="{sec_anchor}" class="sec-heading">{sec_html}</h2>')
        else:
            processed_lines.append(line)

    md_text = "\n".join(processed_lines)
    body_html = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html",
    )

    for placeholder, block in math_tokens.items():
        body_html = body_html.replace(f"<p>{placeholder}</p>", block)
        body_html = body_html.replace(placeholder, block)

    return ChapterInfo(
        number=num,
        part=1 if num <= 12 else 2,
        full_heading=full_heading,
        short_title=short_title,
        anchor=f"ch-{num:02d}",
        word_count=word_count,
        body_html=body_html,
        sections=sections,
    )


def build_toc_html(chapters: list[ChapterInfo], page_map: dict[str, int]) -> str:
    def pg(anchor: str) -> str:
        val = page_map.get(anchor)
        return str(val) if val is not None else "000"

    parts = [
        (1, "Part I", "Linear Theory Spine (Chapters 1–12)", "part-1"),
        (2, "Part II", "Narrative Biography (Chapters 13–23, 2012–December 2026)", "part-2"),
    ]
    blocks: list[str] = []
    for part_num, part_label, part_sub, part_anchor in parts:
        part_chs = [c for c in chapters if c.part == part_num]
        rows: list[str] = []
        for c in part_chs:
            rows.append(
                f'<li class="toc-ch">'
                f'<a href="#{c.anchor}">'
                f'<span class="toc-num">{c.number:02d}</span>'
                f'<span class="toc-title">{html.escape(c.short_title)}</span>'
                f'<span class="toc-dots"></span>'
                f'<span class="toc-pg">{pg(c.anchor)}</span>'
                f"</a></li>"
            )
        blocks.append(
            f'<div class="toc-part">'
            f'<div class="toc-part-head">'
            f'<a href="#{part_anchor}">'
            f'<span class="toc-part-label">{part_label}</span>'
            f'<span class="toc-part-sub">{html.escape(part_sub)}</span>'
            f'<span class="toc-dots"></span>'
            f'<span class="toc-pg">{pg(part_anchor)}</span>'
            f"</a></div>"
            f'<ol class="toc-list">{"".join(rows)}</ol>'
            f"</div>"
        )
    return "\n".join(blocks)


def build_html(chapters: list[ChapterInfo], page_map: dict[str, int]) -> str:
    total_words = sum(c.word_count for c in chapters)
    p1_words = sum(c.word_count for c in chapters if c.part == 1)
    p2_words = sum(c.word_count for c in chapters if c.part == 2)
    toc_html = build_toc_html(chapters, page_map)

    p1_chapters_html = []
    p2_chapters_html = []
    for c in chapters:
        part_tag = "PART I &middot; LINEAR THEORY SPINE" if c.part == 1 else "PART II &middot; NARRATIVE BIOGRAPHY"
        ch_html = (
            f'<section class="chapter" id="{c.anchor}">'
            f'<header class="chapter-opener">'
            f'<div class="ch-kicker">{part_tag}</div>'
            f'<div class="ch-label">Chapter {c.number}</div>'
            f'<h1 class="ch-title">{html.escape(c.short_title)}</h1>'
            f'<div class="ch-rule"></div>'
            f"</header>"
            f'<div class="chapter-body">{c.body_html}</div>'
            f"</section>"
        )
        if c.part == 1:
            p1_chapters_html.append(ch_html)
        else:
            p2_chapters_html.append(ch_html)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>LLM Theory and Biography</title>
<style>
  @page {{
    size: letter;
    margin: 0.92in 1.02in 0.92in 1.02in;
  }}

  @page cover {{
    size: letter;
    margin: 0;
  }}

  @page divider {{
    size: letter;
    margin: 0.92in 1.02in;
  }}

  * {{
    box-sizing: border-box;
  }}

  html, body {{
    margin: 0;
    padding: 0;
    color: #1B1E23;
    background: #FFFFFF;
    font-family: "Palatino Linotype", "Georgia", "Cambria Math", "Noto Serif SC", "Segoe UI Emoji", serif;
    font-size: 10.4pt;
    line-height: 1.56;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
  }}

  /* ---------- COVER PAGE ---------- */
  .cover-page {{
    page: cover;
    width: 8.5in;
    height: 11in;
    background: #131720;
    color: #F4F0E8;
    position: relative;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 1.15in 1.05in 1.0in 1.05in;
    overflow: hidden;
    break-after: page;
  }}

  .cover-frame {{
    position: absolute;
    inset: 0.48in;
    border: 0.75pt solid rgba(196, 159, 102, 0.32);
    pointer-events: none;
  }}

  .cover-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "Segoe UI", "Helvetica Neue", sans-serif;
    font-size: 8.2pt;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #C49F66;
    border-bottom: 0.6pt solid rgba(196, 159, 102, 0.35);
    padding-bottom: 12pt;
  }}

  .cover-center {{
    margin-top: -0.35in;
  }}

  .cover-eyebrow {{
    font-family: "Segoe UI", sans-serif;
    font-size: 9pt;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #C49F66;
    margin-bottom: 18pt;
  }}

  .cover-title {{
    font-family: "Palatino Linotype", "Georgia", serif;
    font-size: 38pt;
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -0.015em;
    color: #FAF7F0;
    margin: 0 0 20pt 0;
  }}

  .cover-rule {{
    width: 78pt;
    height: 2pt;
    background: #C49F66;
    margin: 0 0 22pt 0;
  }}

  .cover-subtitle {{
    font-size: 13pt;
    line-height: 1.55;
    color: #D2CEC4;
    max-width: 5.4in;
    margin: 0 0 34pt 0;
  }}

  .cover-parts {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24pt;
    border-top: 0.6pt solid rgba(244, 240, 232, 0.16);
    padding-top: 20pt;
  }}

  .cover-part-box .cp-label {{
    font-family: "Segoe UI", sans-serif;
    font-size: 7.8pt;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #C49F66;
    margin-bottom: 5pt;
  }}

  .cover-part-box .cp-name {{
    font-size: 11.5pt;
    font-weight: 700;
    color: #FAF7F0;
    margin-bottom: 4pt;
  }}

  .cover-part-box .cp-meta {{
    font-family: "Segoe UI", sans-serif;
    font-size: 8.5pt;
    color: #A9B0BC;
    line-height: 1.45;
  }}

  .cover-bottom {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-top: 0.6pt solid rgba(196, 159, 102, 0.35);
    padding-top: 14pt;
    font-family: "Segoe UI", sans-serif;
    font-size: 8.3pt;
    color: #A9B0BC;
    letter-spacing: 0.04em;
  }}

  .cover-bottom strong {{
    color: #F4F0E8;
    font-weight: 600;
  }}

  /* ---------- COLOPHON / EDITION PAGE ---------- */
  .colophon-page {{
    break-after: page;
    padding-top: 0.6in;
  }}

  .colophon-title {{
    font-size: 21pt;
    font-weight: 700;
    color: #131720;
    margin: 0 0 6pt 0;
  }}

  .colophon-sub {{
    font-size: 11pt;
    color: #5A6270;
    margin: 0 0 28pt 0;
  }}

  .colophon-rule {{
    width: 48pt;
    height: 1.5pt;
    background: #8F6D39;
    margin-bottom: 24pt;
  }}

  .colophon-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18pt 28pt;
    margin-bottom: 30pt;
    padding: 16pt 0;
    border-top: 0.6pt solid #DEDAD1;
    border-bottom: 0.6pt solid #DEDAD1;
  }}

  .colophon-stat-label {{
    font-family: "Segoe UI", sans-serif;
    font-size: 7.5pt;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #7A7F8A;
    margin-bottom: 3pt;
  }}

  .colophon-stat-val {{
    font-size: 11pt;
    font-weight: 700;
    color: #131720;
    font-variant-numeric: tabular-nums;
  }}

  .colophon-notes {{
    font-size: 9.6pt;
    line-height: 1.62;
    color: #3A3F47;
  }}

  .colophon-notes p {{
    margin: 0 0 11pt 0;
  }}

  /* ---------- TABLE OF CONTENTS ---------- */
  .toc-page {{
    break-after: page;
  }}

  .toc-header {{
    margin-bottom: 20pt;
    padding-bottom: 10pt;
    border-bottom: 1.2pt solid #131720;
  }}

  .toc-kicker {{
    font-family: "Segoe UI", sans-serif;
    font-size: 7.8pt;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #8F6D39;
    margin-bottom: 4pt;
  }}

  .toc-h1 {{
    font-size: 22pt;
    font-weight: 700;
    color: #131720;
    margin: 0;
  }}

  .toc-part {{
    margin-bottom: 18pt;
  }}

  .toc-part-head {{
    margin-bottom: 7pt;
    padding-bottom: 4pt;
    border-bottom: 0.6pt solid #D9D5CC;
  }}

  .toc-part-head a {{
    display: flex;
    align-items: baseline;
    text-decoration: none;
    color: #131720;
  }}

  .toc-part-label {{
    font-family: "Segoe UI", sans-serif;
    font-size: 8.2pt;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #8F6D39;
    margin-right: 10pt;
    white-space: nowrap;
  }}

  .toc-part-sub {{
    font-size: 10.2pt;
    font-weight: 700;
    color: #131720;
  }}

  .toc-list {{
    list-style: none;
    margin: 0;
    padding: 0;
  }}

  .toc-ch {{
    margin: 0 0 4.5pt 0;
    break-inside: avoid;
  }}

  .toc-ch a {{
    display: flex;
    align-items: flex-end;
    text-decoration: none;
    color: #242830;
    font-size: 9.4pt;
    line-height: 1.38;
  }}

  .toc-num {{
    font-family: "Segoe UI", sans-serif;
    font-size: 8.2pt;
    font-weight: 700;
    color: #8F6D39;
    width: 22pt;
    flex-shrink: 0;
    align-self: flex-start;
    padding-top: 1.5pt;
    font-variant-numeric: tabular-nums;
  }}

  .toc-title {{
    flex-shrink: 1;
  }}

  .toc-dots {{
    flex: 1 0 18pt;
    border-bottom: 0.75pt dotted #C7C2B7;
    margin: 0 8pt;
    transform: translateY(-2pt);
  }}

  .toc-pg {{
    font-family: "Segoe UI", sans-serif;
    font-size: 8.8pt;
    font-weight: 600;
    color: #4A505C;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}

  /* ---------- PART DIVIDER PAGES ---------- */
  .part-divider {{
    page: divider;
    break-before: page;
    break-after: page;
    height: 9.1in;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 0 0.2in;
  }}

  .part-numeral {{
    font-family: "Segoe UI", sans-serif;
    font-size: 10pt;
    font-weight: 700;
    letter-spacing: 0.26em;
    text-transform: uppercase;
    color: #8F6D39;
    margin-bottom: 14pt;
  }}

  .part-title {{
    font-size: 31pt;
    font-weight: 700;
    line-height: 1.14;
    color: #131720;
    margin: 0 0 16pt 0;
  }}

  .part-rule {{
    width: 64pt;
    height: 2pt;
    background: #8F6D39;
    margin-bottom: 18pt;
  }}

  .part-desc {{
    font-size: 11.5pt;
    line-height: 1.62;
    color: #464C57;
    max-width: 5.2in;
    margin: 0 0 18pt 0;
  }}

  .part-meta {{
    font-family: "Segoe UI", sans-serif;
    font-size: 8.5pt;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #7A7F8A;
  }}

  /* ---------- CHAPTERS ---------- */
  .chapter {{
    break-before: page;
  }}

  .chapter-opener {{
    padding-top: 0.38in;
    margin-bottom: 24pt;
  }}

  .ch-kicker {{
    font-family: "Segoe UI", sans-serif;
    font-size: 7.6pt;
    font-weight: 600;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #7A7F8A;
    margin-bottom: 8pt;
  }}

  .ch-label {{
    font-family: "Segoe UI", sans-serif;
    font-size: 10pt;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #8F6D39;
    margin-bottom: 6pt;
  }}

  .ch-title {{
    font-size: 21pt;
    font-weight: 700;
    line-height: 1.2;
    color: #131720;
    margin: 0 0 14pt 0;
    break-after: avoid;
  }}

  .ch-rule {{
    width: 100%;
    height: 0.8pt;
    background: linear-gradient(to right, #8F6D39 0%, #8F6D39 54pt, #DEDAD1 54pt, #DEDAD1 100%);
  }}

  .sec-heading {{
    font-family: "Palatino Linotype", "Georgia", serif;
    font-size: 13pt;
    font-weight: 700;
    line-height: 1.3;
    color: #131720;
    margin: 22pt 0 9pt 0;
    padding-bottom: 4pt;
    border-bottom: 0.5pt solid #E6E2D9;
    break-after: avoid;
    page-break-after: avoid;
  }}

  .sec-num {{
    color: #8F6D39;
    margin-right: 3pt;
  }}

  .chapter-body p {{
    margin: 0 0 9.5pt 0;
    text-align: justify;
    hyphens: auto;
    orphans: 3;
    widows: 3;
  }}

  .chapter-body strong {{
    color: #12151B;
    font-weight: 700;
  }}

  .chapter-body em {{
    font-style: italic;
  }}

  .chapter-body code {{
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 8.6pt;
    background: #F4F2EC;
    color: #22262E;
    padding: 0.8pt 3.2pt;
    border-radius: 2pt;
    border: 0.4pt solid #E5E1D8;
    overflow-wrap: break-word;
  }}

  .chapter-body blockquote {{
    margin: 16pt 0;
    padding: 12pt 15pt 10pt 15pt;
    background: #F8F6F1;
    border-left: 2.5pt solid #8F6D39;
    border-top: 0.5pt solid #E6E2D9;
    border-right: 0.5pt solid #E6E2D9;
    border-bottom: 0.5pt solid #E6E2D9;
    border-radius: 0 3pt 3pt 0;
    font-size: 9.6pt;
    line-height: 1.52;
    break-inside: avoid;
  }}

  .chapter-body blockquote p {{
    text-align: left;
    margin: 0 0 7pt 0;
  }}

  .chapter-body blockquote p:last-child {{
    margin-bottom: 0;
  }}

  .equation-block {{
    margin: 14pt 0;
    padding: 10pt 14pt;
    background: #FAF9F6;
    border-top: 0.5pt solid #E6E2D9;
    border-bottom: 0.5pt solid #E6E2D9;
    text-align: center;
    font-family: "Cambria Math", "STIX Two Math", serif;
    font-size: 11pt;
    break-inside: avoid;
  }}

  .chapter-body a {{
    color: #2A4B7C;
    text-decoration: none;
  }}
</style>
</head>
<body>

  <!-- COVER -->
  <section class="cover-page" id="cover">
    <div class="cover-frame"></div>
    <div class="cover-top">
      <span>Complete 23-Chapter Monograph</span>
      <span>2012 &ndash; December 2026</span>
    </div>
    <div class="cover-center">
      <div class="cover-eyebrow">Theory &amp; Investigative History</div>
      <h1 class="cover-title">LLM Theory<br/>and Biography</h1>
      <div class="cover-rule"></div>
      <p class="cover-subtitle">
        A unified technical spine and narrative chronicle of modern large language models,
        from byte-pair tokenization and FlashAttention to the frontier labs, benchmarks,
        formal proofs, and open questions of December 2026.
      </p>
      <div class="cover-parts">
        <div class="cover-part-box">
          <div class="cp-label">Part I &middot; Chapters 1&ndash;12</div>
          <div class="cp-name">Linear Theory Spine</div>
          <div class="cp-meta">Mechanics, scaling laws, post-training, inference, compression, agents, interpretability, post-Transformer architectures, and consciousness frameworks ({p1_words:,} words).</div>
        </div>
        <div class="cover-part-box">
          <div class="cp-label">Part II &middot; Chapters 13&ndash;23</div>
          <div class="cp-name">Narrative Biography</div>
          <div class="cp-meta">Fourteen years of labs, leaks, board coups, distillation wars, sandbox escapes, welfare debates, formal math proofs, and commercial gravity ({p2_words:,} words).</div>
        </div>
      </div>
    </div>
    <div class="cover-bottom">
      <div><strong>Complete Edition</strong> &middot; {total_words:,} Words</div>
      <div>Typeset Monograph &middot; December 2026</div>
    </div>
  </section>

  <!-- COLOPHON / EDITION NOTES -->
  <section class="colophon-page" id="edition-notes">
    <h1 class="colophon-title">LLM Theory and Biography</h1>
    <div class="colophon-sub">Complete 23-Chapter Edition</div>
    <div class="colophon-rule"></div>
    <div class="colophon-grid">
      <div>
        <div class="colophon-stat-label">Structure</div>
        <div class="colophon-stat-val">2 Parts &middot; 23 Chapters</div>
      </div>
      <div>
        <div class="colophon-stat-label">Total Length</div>
        <div class="colophon-stat-val">{total_words:,} Words</div>
      </div>
      <div>
        <div class="colophon-stat-label">Part I &middot; Linear Theory Spine</div>
        <div class="colophon-stat-val">Chapters 1&ndash;12 &middot; {p1_words:,} Words</div>
      </div>
      <div>
        <div class="colophon-stat-label">Part II &middot; Narrative Biography</div>
        <div class="colophon-stat-val">Chapters 13&ndash;23 &middot; {p2_words:,} Words</div>
      </div>
    </div>
    <div class="colophon-notes">
      <p><strong>How to read this edition.</strong> Part I builds the full technical foundation of modern language models in strict linear order. Every mathematical concept stays at or below UK A-level Further Mathematics, pairing intuitive analogies with concrete operational numbers and cost trade-offs.</p>
      <p><strong>Part II shifts register to investigative nonfiction.</strong> Covering fourteen years from AlexNet on two gaming GPUs in Toronto (2012) through December 18, 2026, Chapters 13 through 23 trace the eleven major frontier laboratories across technical papers, system cards, government advisories, legal filings, and financial reporting, without equations or ungrounded speculation. Disputed allegations, unverified rumors, and unaudited private-company reports are distinguished directly in prose.</p>
      <p><strong>Navigation.</strong> Every entry in the Table of Contents links directly to its corresponding Part or Chapter, and the PDF outline panel provides three-level bookmark navigation across Parts, Chapters, and numbered sections.</p>
    </div>
  </section>

  <!-- TABLE OF CONTENTS -->
  <section class="toc-page" id="toc">
    <div class="toc-header">
      <div class="toc-kicker">Navigation</div>
      <h1 class="toc-h1">Contents</h1>
    </div>
    {toc_html}
  </section>

  <!-- PART I DIVIDER -->
  <section class="part-divider" id="part-1">
    <div class="part-numeral">Part I</div>
    <h1 class="part-title">Linear Theory Spine</h1>
    <div class="part-rule"></div>
    <p class="part-desc">
      How modern language models work from raw bytes upward: embeddings, self-attention,
      data curation, distributed scaling, post-training taste, serving hardware,
      quantization, sparse experts, tool-using agents, interpretability, post-Transformer
      hybrids, and the philosophical boundary of machine consciousness.
    </p>
    <div class="part-meta">Chapters 1 &ndash; 12 &middot; {p1_words:,} Words</div>
  </section>

  {"".join(p1_chapters_html)}

  <!-- PART II DIVIDER -->
  <section class="part-divider" id="part-2">
    <div class="part-numeral">Part II</div>
    <h1 class="part-title">Narrative Biography</h1>
    <div class="part-rule"></div>
    <p class="part-desc">
      Fourteen years of human decisions, technical surprises, and institutional strain:
      from two consumer gaming graphics cards in Toronto and eight rebels at Google to
      the boardroom coup, open-weight rebellions, distillation wars, sandbox escapes,
      machine-welfare deadlocks, seventeen-million-line proofs, and December 2026.
    </p>
    <div class="part-meta">Chapters 13 &ndash; 23 &middot; 2012 &ndash; December 2026 &middot; {p2_words:,} Words</div>
  </section>

  {"".join(p2_chapters_html)}

</body>
</html>
"""


def render_pdf_headless(browser: pathlib.Path, html_path: pathlib.Path, pdf_path: pathlib.Path) -> None:
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-extensions",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        creationflags=creationflags,
        timeout=180,
    )
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Headless print-to-pdf failed ({res.returncode}): {res.stderr}")


def extract_anchor_pages(pdf_path: pathlib.Path, chapters: list[ChapterInfo]) -> dict[str, int]:
    """Read Chrome's named destinations and resolve all section pages via PyMuPDF."""
    doc = pymupdf.open(pdf_path)
    try:
        names = doc.resolve_names()
        page_map: dict[str, int] = {}
        for anchor, target in names.items():
            if isinstance(target, dict) and "page" in target:
                page_map[anchor] = int(target["page"]) + 1

        # Resolve fixed front-matter pages explicitly.
        page_map.setdefault("cover", 1)
        page_map.setdefault("edition-notes", 2)
        page_map.setdefault("toc", 3)

        # Resolve every H2 section heading inside its chapter's page span using normalized text matching.
        def _norm(s: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

        ch_starts = sorted(
            [(page_map[c.anchor], c) for c in chapters if c.anchor in page_map],
            key=lambda x: x[0],
        )
        total_pages = len(doc)
        page_norm_cache: dict[int, str] = {}
        for idx, (start_p, ch) in enumerate(ch_starts):
            end_p = ch_starts[idx + 1][0] - 1 if idx + 1 < len(ch_starts) else total_pages
            cursor_p = start_p
            for sec in ch.sections:
                if sec.anchor in page_map:
                    cursor_p = page_map[sec.anchor]
                    continue
                target_norm = _norm(re.sub(r"[`*_]", "", sec.title))
                found_p = cursor_p
                for pno in range(cursor_p, end_p + 1):
                    if pno not in page_norm_cache:
                        page_norm_cache[pno] = _norm(doc[pno - 1].get_text("text"))
                    if target_norm in page_norm_cache[pno]:
                        found_p = pno
                        break
                page_map[sec.anchor] = found_p
                cursor_p = found_p
        return page_map
    finally:
        doc.close()


def stamp_headers_footers_and_bookmarks(
    pdf_path: pathlib.Path,
    out_path: pathlib.Path,
    chapters: list[ChapterInfo],
    page_map: dict[str, int],
) -> tuple[int, int]:
    doc = pymupdf.open(pdf_path)
    try:
        total_pages = len(doc)

        # Build sorted list of (start_page, chapter) to know which chapter owns each page.
        ch_starts = sorted(
            [(page_map[c.anchor], c) for c in chapters if c.anchor in page_map],
            key=lambda x: x[0],
        )
        opener_pages = {p for p, _ in ch_starts}
        skip_pages = set()
        for special in ("cover", "edition-notes", "toc", "part-1", "part-2"):
            if special in page_map:
                skip_pages.add(page_map[special])
        # Also skip every TOC continuation page up to part-1.
        toc_start = page_map.get("toc", 3)
        p1_start = page_map.get("part-1", toc_start + 1)
        for p in range(1, p1_start + 1):
            skip_pages.add(p)

        # Build page -> chapter mapping.
        page_to_ch: dict[int, ChapterInfo] = {}
        for idx, (start_p, ch) in enumerate(ch_starts):
            end_p = ch_starts[idx + 1][0] - 1 if idx + 1 < len(ch_starts) else total_pages
            for p in range(start_p, end_p + 1):
                if p not in skip_pages:
                    page_to_ch[p] = ch

        # Stamp crisp running headers & page numbers.
        header_color = (0.45, 0.47, 0.51)
        rule_color = (0.85, 0.83, 0.79)
        footer_color = (0.35, 0.38, 0.42)

        for pno in range(1, total_pages + 1):
            if pno in skip_pages:
                continue
            page = doc[pno - 1]
            rect = page.rect
            margin_x = 73.44  # 1.02 in
            ch = page_to_ch.get(pno)

            # Running header only on continuation pages (not chapter openers).
            if ch is not None and pno not in opener_pages:
                part_label = "PART I  ·  LINEAR THEORY SPINE" if ch.part == 1 else "PART II  ·  NARRATIVE BIOGRAPHY"
                short = ch.short_title
                if len(short) > 54:
                    short = short[:54].rsplit(" ", 1)[0].rstrip(",;:-& ") + "..."
                right_label = f"Chapter {ch.number}: {short}"

                y_head = 44.0
                page.insert_text(
                    (margin_x, y_head),
                    part_label,
                    fontname="helv",
                    fontsize=7.2,
                    color=header_color,
                )
                right_w = pymupdf.get_text_length(right_label, fontname="helv", fontsize=7.5)
                page.insert_text(
                    (rect.width - margin_x - right_w, y_head),
                    right_label,
                    fontname="helv",
                    fontsize=7.5,
                    color=header_color,
                )
                page.draw_line(
                    (margin_x, y_head + 5.5),
                    (rect.width - margin_x, y_head + 5.5),
                    color=rule_color,
                    width=0.45,
                )

            # Centered page number on all chapter pages (openers + body).
            pnum_str = str(pno)
            pnum_w = pymupdf.get_text_length(pnum_str, fontname="helv", fontsize=8.5)
            page.insert_text(
                ((rect.width - pnum_w) / 2.0, rect.height - 36.0),
                pnum_str,
                fontname="helv",
                fontsize=8.5,
                color=footer_color,
            )

        # Build 3-level hierarchical PDF bookmark outline.
        toc: list[list[object]] = []
        toc.append([1, "Cover", page_map.get("cover", 1)])
        toc.append([1, "Edition Notes", page_map.get("edition-notes", 2)])
        toc.append([1, "Contents", page_map.get("toc", 3)])

        for part_num, part_title, part_anchor in [
            (1, "Part I: Linear Theory Spine (Chapters 1–12)", "part-1"),
            (2, "Part II: Narrative Biography (Chapters 13–23)", "part-2"),
        ]:
            toc.append([1, part_title, page_map.get(part_anchor, 1)])
            for c in [ch for ch in chapters if ch.part == part_num]:
                ch_p = page_map.get(c.anchor, 1)
                toc.append([2, f"Chapter {c.number}: {c.short_title}", ch_p])
                for s in c.sections:
                    sec_p = page_map.get(s.anchor, ch_p)
                    toc.append([3, s.title, sec_p])

        doc.set_toc(toc)
        doc.set_metadata(
            {
                "title": "LLM Theory and Biography",
                "author": "LLM Theory and Biography",
                "subject": "Part I: Linear Theory Spine (Ch 1-12) & Part II: Narrative Biography, 2012-December 2026 (Ch 13-23)",
                "keywords": "LLM, Transformers, Attention, Scaling Laws, AI History, Interpretability, Alignment",
                "creator": "book/build_pdf.py (Chromium + PyMuPDF)",
            }
        )
        doc.save(out_path, garbage=4, deflate=True)
        return total_pages, len(toc)
    finally:
        doc.close()


def main() -> None:
    browser = find_browser()
    chapters = [parse_chapter(i) for i in range(1, 24)]

    with tempfile.TemporaryDirectory(prefix="llm_book_pdf_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        html_p1 = tmp / "book_pass1.html"
        pdf_p1 = tmp / "book_pass1.pdf"
        html_p2 = tmp / "book_pass2.html"
        pdf_p2 = tmp / "book_pass2.pdf"

        # Pass 1: render with placeholder TOC page numbers to discover exact page positions.
        html_p1.write_text(build_html(chapters, {}), encoding="utf-8")
        render_pdf_headless(browser, html_p1, pdf_p1)
        page_map = extract_anchor_pages(pdf_p1, chapters)

        # Pass 2: inject exact page numbers into TOC and re-render.
        html_p2.write_text(build_html(chapters, page_map), encoding="utf-8")
        render_pdf_headless(browser, html_p2, pdf_p2)
        final_page_map = extract_anchor_pages(pdf_p2, chapters)

        # Verify page numbers did not drift between pass 1 and pass 2; re-run pass 3 if needed.
        if final_page_map != page_map:
            html_p2.write_text(build_html(chapters, final_page_map), encoding="utf-8")
            render_pdf_headless(browser, html_p2, pdf_p2)
            final_page_map = extract_anchor_pages(pdf_p2, chapters)

        total_pages, bookmark_count = stamp_headers_footers_and_bookmarks(
            pdf_p2, OUTPUT_PDF, chapters, final_page_map
        )

    size_mb = OUTPUT_PDF.stat().st_size / (1024 * 1024)
    print(f"Built: {OUTPUT_PDF}")
    print(f"Pages: {total_pages} | Bookmarks: {bookmark_count} | Size: {size_mb:.2f} MB")
    print(f"Part I starts p.{final_page_map.get('part-1')} | Ch 1 p.{final_page_map.get('ch-01')} | Part II p.{final_page_map.get('part-2')} | Ch 13 p.{final_page_map.get('ch-13')} | Ch 23 p.{final_page_map.get('ch-23')}")


if __name__ == "__main__":
    main()
