"""Export INFORME_TE-QPINN.md to HTML (figures from .png links shown after each paragraph) and PDF.

Usage: python export_informe.py   (needs `markdown`, and Chrome or Edge for the PDF; Linux or Windows)
"""
import os, re, shutil, subprocess, markdown
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
MD, HTML, PDF = (os.path.join(HERE, f"INFORME_TE-QPINN.{e}") for e in ("md", "html", "pdf"))
CSS = """body{font-family:'DejaVu Sans',sans-serif;font-size:10pt;line-height:1.45;max-width:180mm;margin:auto;color:#222}
h1{font-size:17pt;border-bottom:2px solid #444;padding-bottom:4px}h2{font-size:13.5pt;margin-top:1.6em;border-bottom:1px solid #bbb}
h3{font-size:11.5pt}table{border-collapse:collapse;margin:.6em 0;font-size:8.8pt;page-break-inside:avoid}
th,td{border:1px solid #bbb;padding:3px 6px;text-align:left}th{background:#eee}code{font-size:8.5pt;background:#f3f3f3;padding:0 2px}
figure{margin:.5em 0;text-align:center;page-break-inside:avoid}img{max-width:100%;max-height:105mm}figcaption{font-size:8pt;color:#666}
a{color:#1a4f8b;text-decoration:none}@page{size:A4;margin:16mm 14mm}"""


def add_figures(html):
    def para(m):
        figs = [p for p in re.findall(r'href="([^"]+\.png)"', m.group(0)) if os.path.exists(os.path.join(HERE, p))]
        return m.group(0) + "".join(
            f'<figure><img src="{Path(HERE, p).as_uri()}"><figcaption>{p}</figcaption></figure>' for p in figs)
    return re.sub(r"<p>.*?</p>", para, html, flags=re.S)


with open(MD, encoding="utf-8") as f:
    text = f.read()
body = add_figures(markdown.markdown(text, extensions=["tables", "fenced_code"]))
title = re.search(r"^# (.+)$", text, re.M).group(1)
with open(HTML, "w", encoding="utf-8") as f:
    f.write(f'<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")


def find_browser():
    """Chrome/Chromium/Edge executable on Linux, macOS or Windows (None if not found)."""
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        if shutil.which(name):
            return shutil.which(name)
    pf = [os.environ.get(k, "") for k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
    for base in filter(None, pf):
        for rel in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe"):
            if os.path.exists(os.path.join(base, rel)):
                return os.path.join(base, rel)
    return None


browser = find_browser()
if browser is None:
    print("ok", HTML, "(no se encontró Chrome ni Edge: abre el HTML y usa Imprimir > Guardar como PDF)")
else:
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={PDF}", Path(HTML).as_uri()],
                   check=True, capture_output=True)
    print("ok", HTML, PDF)
