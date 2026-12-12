"""Build Word (.docx) versions of the ATC documentation, with the Mermaid diagrams rendered as images.

    python3 doc/tools/build_word.py            # writes doc/word/*.docx

Markdown -> HTML (python-markdown: tables, fenced code) -> .docx (LibreOffice headless). Diagrams come from
doc/tools/render_mermaid.mjs (host Chromium + mermaid 12.4.0, see that file).
"""
import base64
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

DOC = Path(__file__).resolve().parent.parent
DOCS = ["DGX-SPARK-DEPLOYMENT.md", "HELM-INSTALL.md", "architecture.md"]
OUT = DOC / "word"
CSS = """body { font-family: Calibri, Arial, sans-serif; font-size: 10.5pt; }
h1 { color: #1E54CC; } h2 { color: #1E54CC; border-bottom: 1px solid #ccc; } h3 { color: #333; }
table { border-collapse: collapse; } th, td { border: 1px solid #999; padding: 3px 6px; font-size: 9pt; }
th { background: #e8eefc; } pre, code { font-family: Consolas, monospace; font-size: 8.5pt; }
pre { background: #f4f4f4; border: 1px solid #ddd; padding: 6px; white-space: pre-wrap; }"""


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        img_dir = Path(tmp) / "img"
        subprocess.run(["node", str(DOC / "tools" / "render_mermaid.mjs"), str(img_dir), *[str(DOC / d) for d in DOCS]],
                       check=True)
        OUT.mkdir(exist_ok=True)
        for name in DOCS:
            text = (DOC / name).read_text()
            counter = iter(range(1, 100))

            def image(_match):
                # inline as a data URI: LibreOffice embeds it (file paths would stay external links)
                png = img_dir / f"{Path(name).stem}-{next(counter)}.png"
                return f'<p><img src="data:image/png;base64,{base64.b64encode(png.read_bytes()).decode()}" width="640"/></p>'

            text = re.sub(r"```mermaid\n[\s\S]*?```", image, text)
            # links between the docs point at the Word files
            text = re.sub(r"\]\(([A-Za-z-]+)\.md(#[^)]*)?\)", r"](\1.docx)", text)
            body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
            html = Path(tmp) / f"{Path(name).stem}.html"
            html.write_text(f'<html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>')
            subprocess.run(["soffice", "--headless", "--convert-to", "docx:MS Word 2007 XML", "--outdir", str(OUT), str(html)],
                           check=True, capture_output=True)
            print(f"wrote {OUT / (Path(name).stem + '.docx')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
