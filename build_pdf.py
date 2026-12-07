#!/usr/bin/env python3
"""Compile SHP2_Allosteric_Latch_Tunnel_Preprint.md to a Typeset Academic PDF via Headless Google Chrome.

Portable, zero-hardcoded-path typesetter enforcing:
  - US Letter (612 x 792 pt) with 0.651 in (46.87 pt) left/right margins -> 518.2 pt content width
  - Headless Google Chrome / Chromium (--headless=new --print-to-pdf) with pure-Python PyMuPDF Story fallback
  - Full-width figure containers (518.2 pt embedded width; >= 6.30 pt min printed figure font)
  - Strict CSS pagination: orphans: 2; widows: 2; break-after: avoid on headings/captions;
    thead { display: table-header-group; }; Table 5B kept unbroken with header + all 8 SMILES
  - PyMuPDF metadata post-pass setting exact title, author="Jacob M. Bailey", cleared creation/mod dates
  - Comprehensive post-build audit (pages, min non-sup font >= 7.0 pt, 4 figure widths via get_image_rects,
    0 ghost rects on final page, 0 orphaned headings, Table 5B single-page integrity, 8/8 unbroken SMILES,
    0 U+FFFD, 0 LaTeX leaks, 0 /Users/ leaks) + PNG rasterization to .cache/pdf_pages/.

Run via:
  uv run --python 3.12 --with markdown --with pymupdf build_pdf.py
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
import pymupdf as fitz

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "SHP2_Allosteric_Latch_Tunnel_Preprint.md"
PDF_PATH = ROOT / "SHP2_Allosteric_Latch_Tunnel_Preprint.pdf"
CACHE_DIR = ROOT / ".cache"
HTML_CACHE = CACHE_DIR / "preprint_render.html"
PAGES_DIR = CACHE_DIR / "pdf_pages"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
PAGES_DIR.mkdir(parents=True, exist_ok=True)

PDF_TITLE = "Tripartite Allosteric Mapping, Genetic Constraint, and Combination-Partner Pharmacovigilance of Human SHP2"

PDF_CSS = """
@page {
  size: letter;
  margin: 0.62in 0.651in 0.66in 0.651in;
  @top-left {
    content: "Bailey (2026)  |  Tripartite Allosteric Mapping, Genetic Constraint, and Pharmacovigilance of Human SHP2";
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.4pt;
    color: #64748b;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 4pt;
    margin-bottom: 6pt;
    width: 100%;
  }
  @bottom-center {
    content: "Page " counter(page) " of " counter(pages);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.8pt;
    color: #475569;
  }
}
@page :first {
  @top-left { content: none; border-bottom: none; }
}
* {
  box-sizing: border-box;
}
body {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 9.45pt;
  line-height: 1.41;
  color: #1a1a1a;
  margin: 0;
  padding: 0;
  hyphens: none;
  -webkit-hyphens: none;
}
h1 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 15.2pt;
  line-height: 1.23;
  color: #0f172a;
  margin: 0 0 7pt 0;
  padding-bottom: 5pt;
  border-bottom: 1.8pt solid #1d4ed8;
  break-after: avoid;
  page-break-after: avoid;
}
h2 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 11.4pt;
  color: #0f172a;
  border-bottom: 0.85pt solid #cbd5e1;
  padding-bottom: 2.5pt;
  margin-top: 13pt;
  margin-bottom: 6pt;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 10.1pt;
  color: #1e293b;
  margin-top: 10pt;
  margin-bottom: 4pt;
  break-after: avoid;
  page-break-after: avoid;
}
p {
  margin-top: 0;
  margin-bottom: 6pt;
  text-align: justify;
  orphans: 2;
  widows: 2;
}
ul, ol {
  margin-top: 2pt;
  margin-bottom: 6.5pt;
  padding-left: 16pt;
}
li {
  margin-bottom: 3pt;
  text-align: justify;
  orphans: 2;
  widows: 2;
}
blockquote {
  background: #f8fafc;
  border-left: 3pt solid #1d4ed8;
  margin: 7pt 0 9pt 0;
  padding: 6pt 10pt;
  font-size: 9.0pt;
  line-height: 1.38;
  break-inside: avoid;
  page-break-inside: avoid;
}
blockquote ul {
  margin-bottom: 0;
}
hr {
  border: none;
  border-top: 0.75pt solid #cbd5e1;
  margin: 7pt 0;
}
sub, sup {
  font-size: 74%;
  line-height: 0;
  position: relative;
  vertical-align: baseline;
}
sup { top: -0.35em; }
sub { bottom: -0.20em; }
code, pre {
  font-family: "SFMono-Regular", Menlo, Monaco, Consolas, "Courier New", monospace;
  font-size: 7.4pt;
  hyphens: none;
  -webkit-hyphens: none;
}
.nowrap {
  white-space: nowrap;
}
.table-caption {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 8.5pt;
  line-height: 1.32;
  color: #0f172a;
  margin-top: 9pt;
  margin-bottom: 3pt;
  text-align: left;
  break-after: avoid;
  page-break-after: avoid;
}
.table-footnote {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 7.5pt;
  line-height: 1.30;
  color: #475569;
  margin-top: -4pt;
  margin-bottom: 8pt;
  text-align: left;
  break-before: avoid;
  page-break-before: avoid;
}
.keep-together {
  break-inside: avoid;
  page-break-inside: avoid;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 7.25pt;
  line-height: 1.24;
  margin: 3pt 0 8pt 0;
  page-break-inside: auto;
}
thead {
  display: table-header-group;
}
tr {
  break-inside: avoid;
  page-break-inside: avoid;
}
th, td {
  border: 0.5pt solid #cbd5e1;
  padding: 2.4pt 3.0pt;
  vertical-align: middle;
  hyphens: none;
  -webkit-hyphens: none;
}
th {
  background: #eff6ff;
  color: #0f172a;
  font-weight: 700;
  text-align: left;
}
tbody tr:nth-child(even) {
  background: #f8fafc;
}
table.compact-wide {
  font-size: 7.05pt;
  line-height: 1.20;
}
table.compact-wide th, table.compact-wide td {
  padding: 2.1pt 2.3pt;
}
table.smiles-table {
  font-size: 7.2pt;
  table-layout: auto;
}
table.smiles-table th:first-child,
table.smiles-table td:first-child {
  white-space: nowrap;
}
table.smiles-table td code {
  font-size: 7.05pt;
  white-space: nowrap;
  hyphens: none;
  -webkit-hyphens: none;
  background: transparent;
  padding: 0;
}
.fig-block {
  break-inside: avoid;
  page-break-inside: avoid;
  margin: 8pt 0 9pt 0;
  text-align: center;
}
.fig-block img {
  width: 518.2pt;
  max-width: 100%;
  max-height: 6.15in;
  height: auto;
  display: block;
  margin: 0 auto 4pt auto;
}
.fig-tall {
  break-inside: avoid;
  page-break-inside: avoid;
  margin: 6pt 0 8pt 0;
  text-align: center;
}
.fig-tall img {
  width: 518.2pt;
  max-width: 100%;
  max-height: 7.45in;
  height: auto;
  display: block;
  margin: 0 auto 4pt auto;
}
.fig-caption {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 8.1pt;
  line-height: 1.34;
  color: #334155;
  text-align: left;
  margin-top: 3pt;
}
.data-avail ul, .data-avail li {
  text-align: left;
  font-size: 8.8pt;
  line-height: 1.35;
}
.refs ol {
  font-size: 8.0pt;
  line-height: 1.28;
  padding-left: 18pt;
}
.refs li {
  margin-bottom: 1.6pt;
  text-align: left;
  break-inside: avoid;
  page-break-inside: avoid;
}
"""


def find_chrome() -> str | None:
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for cand in (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def preprocess_markdown(md_text: str) -> str:
    """Convert Unicode superscripts/exponents cleanly to HTML <sup> tags and protect CIs/exponents."""
    sup_map = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")

    def repl_sci(m: re.Match[str]) -> str:
        base = m.group(1)
        exp = m.group(2).translate(sup_map).replace("-", "\u2212")
        return f'<span class="nowrap">{base} \u00d7 10<sup>{exp}</sup></span>'

    md_text = re.sub(r"(\d+\.\d+)\s*×\s*10([⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]+)", repl_sci, md_text)
    md_text = md_text.replace("Å²", "Å<sup>2</sup>")
    md_text = re.sub(r"(\(\d+\.\d+–\d+\.\d+\))", r'<span class="nowrap">\1</span>', md_text)
    return md_text


def postprocess_html(html_body: str) -> str:
    """Wrap figure blocks, tag wide/SMILES tables, enforce nowrap headers, and keep Table 5B unbroken."""
    # 1. Wrap figure + italic caption paragraphs inside .fig-block / .fig-tall with resolved file:// URI
    fig_pat = re.compile(
        r'<p><img\s+alt="([^"]*)"\s+src="([^"]+)"\s*/?></p>\s*<p><em>(Figure\s+\d+\..*?)</em></p>',
        flags=re.S,
    )

    def wrap_fig(m: re.Match[str]) -> str:
        alt, src, cap = m.group(1), m.group(2), m.group(3)
        abs_src = (ROOT / src).resolve().as_uri() if not src.startswith(("http://", "https://", "file://")) else src
        cls = "fig-tall" if "Figure4" in src else "fig-block"
        return (
            f'<div class="{cls}">'
            f'<img alt="{alt}" src="{abs_src}" />'
            f'<div class="fig-caption"><em>{cap}</em></div>'
            f'</div>'
        )

    html_body = fig_pat.sub(wrap_fig, html_body)

    # 2. Style table captions and immediately-following italic table footnotes
    html_body = re.sub(
        r"<p><strong>(Table\s+\d+[A-B]?\..*)</strong></p>",
        r'<p class="table-caption"><strong>\1</strong></p>',
        html_body,
    )
    html_body = re.sub(
        r"(</table>\s*)<p><em>(\*.*?)</em></p>",
        r'\1<p class="table-footnote"><em>\2</em></p>',
        html_body,
        flags=re.S,
    )

    # 3. Tag Table 1 (14 cols) and Table 5A (11 cols) as compact-wide; Table 5B as smiles-table
    def classify_tables(m: re.Match[str]) -> str:
        inner = m.group(1)
        if "Canonical Isomeric SMILES" in inner:
            return f'<table class="smiles-table">{inner}</table>'
        n_cols = len(re.findall(r"<th\b", inner.split("</tr>", 1)[0]))
        if n_cols >= 11:
            return f'<table class="compact-wide">{inner}</table>'
        return m.group(0)

    html_body = re.sub(r"<table>(.*?)</table>", classify_tables, html_body, flags=re.S)

    # 4. Enforce white-space: nowrap on Analog ID & o/e headers and Analog ID body cells
    for hdr in ("Analog ID", "LOF o/e", "Mis o/e"):
        html_body = re.sub(
            rf"<th([^>]*)>{re.escape(hdr)}</th>",
            rf'<th\1 class="nowrap">{hdr}</th>',
            html_body,
        )
    html_body = re.sub(
        r"\b(SHP2-(?:TUN|LAT)-\d)\b",
        r'<span class="nowrap">\1</span>',
        html_body,
    )

    # 5. Keep Table 5B (caption + header + all 8 SMILES rows + footnote) and Table 2B cleanly unbroken
    html_body = re.sub(
        r'(<p class="table-caption"><strong>Table\s+5B\..*?</strong></p>\s*<table class="smiles-table">.*?</table>(?:\s*<p class="table-footnote">.*?</p>)?)',
        r'<div class="keep-together">\1</div>',
        html_body,
        flags=re.S,
    )
    html_body = re.sub(
        r'(<p class="table-caption"><strong>Table\s+2B\..*?</strong></p>\s*<table[^>]*>.*?</table>(?:\s*<p class="table-footnote">.*?</p>)?)',
        r'<div class="keep-together">\1</div>',
        html_body,
        flags=re.S,
    )

    # 6. Wrap Data & Code Availability (left-aligned bullets) and References section
    html_body = re.sub(
        r"(<h2>Data\s*&amp;\s*Code\s+Availability</h2>.*?)(?=<hr\s*/?>\s*<h2>(?:\d+\.\s+)?References</h2>|<h2>(?:\d+\.\s+)?References</h2>)",
        r'<div class="data-avail">\1</div>',
        html_body,
        flags=re.S,
    )
    html_body = re.sub(
        r"(<h2>(?:\d+\.\s+)?References</h2>.*)",
        r'<div class="refs">\1</div>',
        html_body,
        flags=re.S,
    )
    return html_body


def render_with_chrome(chrome_bin: str, html_path: Path, pdf_path: Path) -> None:
    cmd = [
        chrome_bin,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if res.returncode != 0 or not pdf_path.exists():
        cmd[1] = "--headless"
        res2 = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if res2.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f"Headless Chrome PDF export failed:\n{res2.stderr}")


def render_with_pymupdf_fallback(full_html: str, pdf_path: Path) -> None:
    story = fitz.Story(html=full_html, archive=fitz.Archive(str(ROOT)))
    page_w, page_h = 612.0, 792.0
    content_rect = fitz.Rect(46.9, 46.0, page_w - 46.9, page_h - 48.0)
    writer = fitz.DocumentWriter(str(pdf_path))
    more = True
    while more:
        dev = writer.begin_page(fitz.Rect(0, 0, page_w, page_h))
        more, _ = story.place(content_rect)
        story.draw(dev)
        writer.end_page()
    writer.close()


def stamp_deterministic_metadata(pdf_path: Path) -> None:
    doc = fitz.open(str(pdf_path))
    doc.set_metadata({
        "title": PDF_TITLE,
        "author": "Jacob M. Bailey",
        "subject": "Structural Pharmacology, Human Genetics, and Combination-Partner Pharmacovigilance of SHP2 (PTPN11)",
        "keywords": "SHP2, PTPN11, allosteric latch, tunnel, covalent lysine, Lys274, FAERS, ClinVar, Open Targets, RDKit",
        "creator": "build_pdf.py (Headless Chrome + PyMuPDF)",
        "creationDate": "",
        "modDate": "",
    })
    tmp_out = pdf_path.with_suffix(".tmp.pdf")
    doc.save(str(tmp_out), garbage=4, deflate=True)
    doc.close()
    tmp_out.replace(pdf_path)


def audit_and_rasterize_pdf() -> None:
    for old in PAGES_DIR.glob("page_*.png"):
        old.unlink()

    doc = fitz.open(str(PDF_PATH))
    n_pages = len(doc)
    full_text = ""
    min_non_sup = 999.0
    min_non_sup_sample = ""
    img_rects_report: list[tuple[int, float, float]] = []
    ufffd = 0
    table5b_pages: set[int] = set()
    orphan_headings: list[str] = []

    with open(ROOT / "shp2_analogs_rdkit.csv", encoding="utf-8") as fh:
        smiles_list = [row["canonical_smiles"].strip() for row in csv.DictReader(fh)]

    for pno, page in enumerate(doc, 1):
        pix = page.get_pixmap(dpi=150)
        pix.save(str(PAGES_DIR / f"page_{pno:02d}.png"))

        txt = page.get_text("text")
        full_text += "\n" + txt
        ufffd += txt.count("\ufffd")
        if "Table 5B." in txt or any(s in txt for s in smiles_list):
            table5b_pages.add(pno)

        # Check embedded image widths via get_image_rects(xref)
        seen_xrefs: set[int] = set()
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            for r in page.get_image_rects(xref):
                img_rects_report.append((pno, round(r.width, 1), round(r.height, 1)))

        d = page.get_text("dict")
        text_blocks = [b for b in d.get("blocks", []) if b.get("type") == 0]
        # Check for orphaned headings (actual h2/h3 headings with font >= 9.8 pt sitting alone in bottom 12% of page)
        body_blocks = [b for b in text_blocks if 45.0 < b["bbox"][1] < 740.0]
        if body_blocks:
            last_blk = max(body_blocks, key=lambda b: b["bbox"][3])
            spans_last = [sp for ln in last_blk.get("lines", []) for sp in ln.get("spans", []) if sp.get("text", "").strip()]
            max_sz_last = max((float(sp.get("size", 0.0)) for sp in spans_last), default=0.0)
            last_txt = " ".join(sp["text"].strip() for sp in spans_last).strip()
            if max_sz_last >= 9.8 and re.match(r"^(?:\d+\.\d+|\d+\.|References|Data\s*&)\s*", last_txt) and last_blk["bbox"][1] > 650.0:
                orphan_headings.append(f"p.{pno}: {last_txt[:60]}")

        for blk in text_blocks:
            for line in blk.get("lines", []):
                for sp in line.get("spans", []):
                    s_txt = sp.get("text", "").strip()
                    if not s_txt:
                        continue
                    flags = int(sp.get("flags", 0))
                    sz = float(sp.get("size", 99.0))
                    is_sup = bool(flags & 1) or (len(s_txt) <= 4 and re.fullmatch(r"[\u2212\-+]?\d+", s_txt) and sz < 7.0)
                    if not is_sup and sz < min_non_sup:
                        min_non_sup = sz
                        min_non_sup_sample = f"p.{pno}: '{s_txt[:35]}' ({sz:.2f} pt)"

    # Check for ghost filled background rects below last text block on final page
    last_page = doc[-1]
    lp_blocks = [b for b in last_page.get_text("dict").get("blocks", []) if b.get("type") == 0 and 45.0 < b["bbox"][1] < 740.0]
    last_text_y = max((b["bbox"][3] for b in lp_blocks), default=45.0)
    ghost_rects = 0
    for dr in last_page.get_drawings():
        r = dr.get("rect")
        if r and dr.get("fill") is not None and r.height > 10.0 and r.y0 > last_text_y + 15.0 and r.y1 < 745.0:
            ghost_rects += 1

    latex_leaks = len(re.findall(r"(\$\$|\\times|\\alpha|\\beta|\\Delta|\\pm)", full_text))
    user_paths = len(re.findall(r"(/Users/|/home/|C:\\Users\\)", full_text))
    unbroken = sum(1 for smi in smiles_list if smi in full_text)
    meta = doc.metadata
    doc.close()

    print(f"PDF built: {PDF_PATH.name} ({PDF_PATH.stat().st_size:,} bytes)")
    print(f"  Pages: {n_pages} (rasterized to .cache/pdf_pages/page_01..{n_pages:02d}.png)")
    print(f"  Author metadata: {meta.get('author')!r}")
    print(f"  Min non-superscript font: {min_non_sup:.2f} pt [{min_non_sup_sample}]")
    print(f"  Embedded images (page, width_pt, height_pt): {img_rects_report}")
    print(f"  Ghost rects on final page: {ghost_rects} | Orphan headings: {orphan_headings}")
    print(f"  Table 5B pages: {sorted(table5b_pages)} | Unbroken SMILES: {unbroken}/{len(smiles_list)}")
    print(f"  U+FFFD: {ufffd} | LaTeX leaks: {latex_leaks} | Local user paths: {user_paths}")

    issues = []
    if ufffd > 0:
        issues.append(f"U+FFFD={ufffd}")
    if latex_leaks > 0:
        issues.append(f"LaTeX leaks={latex_leaks}")
    if user_paths > 0:
        issues.append(f"User path leaks={user_paths}")
    if unbroken < len(smiles_list):
        issues.append(f"Unbroken SMILES {unbroken}/{len(smiles_list)}")
    if min_non_sup < 7.0:
        issues.append(f"min_non_sup={min_non_sup:.2f} < 7.0")
    if len(img_rects_report) != 4 or any(w < 515.0 for _, w, _ in img_rects_report):
        issues.append(f"Figure widths invalid: {img_rects_report}")
    if ghost_rects > 0:
        issues.append(f"Ghost rects on final page: {ghost_rects}")
    if orphan_headings:
        issues.append(f"Orphan headings: {orphan_headings}")
    if len(table5b_pages) != 1:
        issues.append(f"Table 5B split across pages: {sorted(table5b_pages)}")

    if issues:
        print("[FAIL] PDF quality audit failed: " + "; ".join(issues), file=sys.stderr)
        sys.exit(1)
    print("[PASS] Headless Chrome PDF passed 100% of typography, figure-width, and layout gates!")


def build_pdf() -> None:
    md_raw = MD_PATH.read_text(encoding="utf-8")
    md_prep = preprocess_markdown(md_raw)
    html_body = markdown.markdown(md_prep, extensions=["tables", "fenced_code", "sane_lists"])
    html_body = postprocess_html(html_body)

    full_html = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\" />\n"
        f"<title>{PDF_TITLE}</title>\n"
        "<meta name=\"author\" content=\"Jacob M. Bailey\" />\n"
        f"<style>{PDF_CSS}</style>\n</head>\n<body>\n{html_body}\n</body>\n</html>\n"
    )
    HTML_CACHE.write_text(full_html, encoding="utf-8")

    chrome = find_chrome()
    if chrome:
        print(f"Rendering {PDF_PATH.name} via Headless Chrome ({Path(chrome).name})...")
        render_with_chrome(chrome, HTML_CACHE, PDF_PATH)
    else:
        print(f"Chrome not found; falling back to PyMuPDF Story -> {PDF_PATH.name}")
        render_with_pymupdf_fallback(full_html, PDF_PATH)

    stamp_deterministic_metadata(PDF_PATH)
    audit_and_rasterize_pdf()


if __name__ == "__main__":
    build_pdf()
