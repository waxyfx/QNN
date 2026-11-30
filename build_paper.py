"""
build_paper.py — собирает REPORT.md в PDF-статью.

    python build_paper.py

Как это работает:
  1. Формулы $$...$$ рисуются matplotlib (mathtext) в SVG — без LaTeX и без интернета.
  2. REPORT.md → HTML библиотекой `markdown` (таблицы, блоки кода).
  3. Картинки ![Figure N. ...](plots/x.png) превращаются в <figure> с подписью.
  4. Microsoft Edge в headless-режиме печатает HTML в PDF (A4, номера страниц).
Промежуточные файлы создаются во временной папке и удаляются.
REPORT.md остаётся единственным редактируемым источником текста.
"""
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "REPORT.md"
OUT = ROOT / "Research_Paper_QNN_Noise_and_Circuit_Depth.pdf"
EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm;
        @bottom-center { content: counter(page) " / " counter(pages);
                         font: 9pt 'Cambria', serif; color: #555; } }
html { font-family: 'Cambria', 'Cambria Math', 'Segoe UI Symbol', Georgia, serif;
       font-size: 10.3pt; line-height: 1.42; color: #111; }
body { margin: 0; }
h1 { font-size: 17pt; line-height: 1.25; text-align: center; margin: 0 0 6pt 0; }
.subtitle { text-align: center; color: #444; font-size: 9.5pt; margin-bottom: 10pt; }
h2 { font-size: 13pt; margin: 16pt 0 5pt 0; border-bottom: 0.6pt solid #999; padding-bottom: 2pt;
     break-after: avoid; }
h3 { font-size: 11pt; margin: 11pt 0 4pt 0; break-after: avoid; }
p, li { text-align: justify; hyphens: auto; }
p { margin: 4pt 0 6pt 0; }
ul, ol { margin: 3pt 0 6pt 0; padding-left: 18pt; }
li { margin: 1.5pt 0; }
hr { border: none; border-top: 0.6pt solid #bbb; margin: 10pt 0; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.8pt; }
pre { font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size: 8.3pt; background: #f6f6f4;
      border: 0.5pt solid #ddd; padding: 6pt 8pt; white-space: pre; overflow: hidden;
      break-inside: avoid; margin: 6pt 0 2pt 0; }
table { border-collapse: collapse; width: 100%; font-size: 8.2pt; margin: 3pt 0 10pt 0;
        break-inside: avoid; }
th, td { border-top: 0.4pt solid #ccc; border-bottom: 0.4pt solid #ccc; padding: 2.2pt 4pt;
         text-align: left; vertical-align: top; }
th { background: #eeeeea; border-top: 1pt solid #333; border-bottom: 0.8pt solid #333; }
tr:last-child td { border-bottom: 1pt solid #333; }
p.tcap { font-size: 9pt; margin: 10pt 0 2pt 0; break-after: avoid; text-align: left; }
p.fcap { font-size: 9pt; margin: 2pt 0 10pt 0; text-align: left; }
figure { margin: 8pt 0 10pt 0; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 100mm; object-fit: contain; }
figcaption { font-size: 9pt; text-align: left; margin-top: 3pt; }
.eq { display: flex; align-items: center; justify-content: center; margin: 6pt 0; break-inside: avoid; }
.eq img { height: auto; }
.eq .no { position: absolute; right: 18mm; font-size: 10pt; }
.eqwrap { position: relative; }
.keywords { font-size: 9.5pt; }
.abstract { background: #f7f7f4; border-left: 2.5pt solid #2a78d6; padding: 6pt 10pt; margin: 6pt 0 8pt 0; }
.abstract p { margin: 3pt 0; }
.refs p { text-align: left; font-size: 9pt; margin: 2pt 0 4pt 0; padding-left: 18pt; text-indent: -18pt;
          word-break: break-word; }
a { color: #1a5aa8; text-decoration: none; }
sub, sup { font-size: 72%; line-height: 0; }
"""


def render_equation(tex, path):
    plt.rcParams["mathtext.fontset"] = "cm"
    tex = tex.replace("\\frac", "\\dfrac")      # дроби в «выключном» размере, как в LaTeX
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=14)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig)


def build_html(tmp: Path) -> Path:
    text = SRC.read_text(encoding="utf-8")

    # 1) display equations → SVG with numbers
    eqs = re.findall(r"^\$\$(.+?)\$\$\s*$", text, flags=re.M)
    for i, tex in enumerate(eqs, 1):
        svg = tmp / f"eq{i}.svg"
        render_equation(tex, svg)
        block = (f'<div class="eqwrap"><div class="eq"><img src="{svg.name}" alt="Equation {i}">'
                 f'<span class="no">({i})</span></div></div>')
        text = text.replace(f"$${tex}$$", block, 1)
    print(f"  equations rendered: {len(eqs)}")

    # 2) figures: copy images, keep caption in alt text
    (tmp / "plots").mkdir()
    for img in set(re.findall(r"\]\((plots/[^)]+)\)", text)):
        shutil.copy(ROOT / img, tmp / img)

    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])

    # 3) <p><img alt="Figure N. caption" src=...></p> → <figure>
    from PIL import Image   # Pillow — зависимость matplotlib, отдельной установки не требует

    def fig_repl(m):
        alt, src = html.unescape(m.group(1)), m.group(2)
        mm = re.match(r"(Figure [A-Z]?\d+\.)\s*(.*)", alt, flags=re.S)
        label, rest = (mm.group(1), mm.group(2)) if mm else ("", alt)
        w, h = Image.open(tmp / src).size
        width = "100%" if w / h > 2.0 else "76%"     # широкие многопанельные — на всю ширину
        return (f'<figure><img src="{src}" style="width:{width}" alt="{html.escape(label)}">'
                f'<figcaption><b>{html.escape(label)}</b> {html.escape(rest)}</figcaption></figure>')
    body, nfig = re.subn(r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?></p>', fig_repl, body)
    print(f"  figures embedded: {nfig}")

    # 4) captions for tables and the code-block figure
    body = re.sub(r"<p><strong>(Table \d+\.)</strong>", r'<p class="tcap"><strong>\1</strong>', body)
    body = re.sub(r"<p><strong>(Figure \d+\.)</strong>", r'<p class="fcap"><strong>\1</strong>', body)

    # 5) title block, abstract box, references block
    body = body.replace("</h1>", '</h1>\n<div class="subtitle">Reproducible simulation study · '
                                  'PennyLane 0.45.1 · 30 November 2026</div>', 1)
    body = body.replace("<p><strong>Keywords:</strong>", '<p class="keywords"><strong>Keywords:</strong>')
    body = re.sub(r"(<h2>Abstract</h2>)(.*?)(<hr\s*/?>)", r'\1<div class="abstract">\2</div>\3',
                  body, count=1, flags=re.S)
    body = re.sub(r"(<h2>References</h2>)(.*?)(<h2>)", r'\1<div class="refs">\2</div>\3',
                  body, count=1, flags=re.S)
    body = re.sub(r"(https?://[^\s<]+)", r'<a href="\1">\1</a>', body)

    title = re.search(r"^# (.+)$", text, flags=re.M).group(1)
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    out = tmp / "paper.html"
    out.write_text(page, encoding="utf-8")
    return out


def print_pdf(html_path: Path, pdf_path: Path):
    edge = next((p for p in EDGE_CANDIDATES if p.exists()), None)
    if edge is None:
        sys.exit("Microsoft Edge not found: open the HTML in a browser and print to PDF manually.")
    cmd = [str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
           "--run-all-compositor-stages-before-draw", "--virtual-time-budget=10000",
           f"--user-data-dir={html_path.parent / 'edge-profile'}",
           f"--print-to-pdf={pdf_path}", html_path.as_uri()]
    subprocess.run(cmd, check=True, timeout=180, capture_output=True)
    if not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
        sys.exit("PDF was not produced")


def main():
    with tempfile.TemporaryDirectory(prefix="paper_") as d:
        tmp = Path(d)
        print("building HTML ...")
        page = build_html(tmp)
        print("printing PDF with Edge ...")
        pdf_tmp = tmp / "paper.pdf"
        print_pdf(page, pdf_tmp)
        shutil.copy(pdf_tmp, OUT)
        if "--keep-html" in sys.argv:
            shutil.copytree(tmp, ROOT / "paper_html", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("edge-profile"))
    print(f"saved {OUT.name} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
