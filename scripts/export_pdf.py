#!/usr/bin/env python
"""【Entry Point】把本專案的 HTML 報告匯出成 PDF（版面縮放到頁寬、圖不跨頁切開）。

適用：build_report.py 的實驗報告（8 組實驗 + 方法總覽，自動展開所有分頁）、compare_batches、
feature_selection、build_features、noise_floor、compare_loso 的報告。

做法：
  1. 產生一份「列印版」HTML（放在原報告旁邊，相對路徑的圖片照樣讀得到）：
     * 實驗報告：拿掉頂端導覽列，展開所有實驗分頁，每組實驗從新的一頁開始
     * 整份依「頁寬 ÷ 報告設計寬度」等比例縮放，版面和螢幕上一樣（不會擠成單欄）
     * 圖片、圖卡、表格列、流程步驟設為不可跨頁切開；單張圖最高不超過一頁
  2. 用無頭瀏覽器列印成 PDF：優先使用 Playwright；沒有時使用電腦上的 Microsoft Edge / Google Chrome
     （Windows 11 內建 Edge，不需要另外安裝）

用法：
    python scripts/export_pdf.py outputs/batch_20261126_084355/report.html
    python scripts/export_pdf.py outputs/batch_.../report.html --portrait            # 直式（預設橫式，較適合寬版報告）
    python scripts/export_pdf.py outputs/feature_selection/<run>/report.html -o fs.pdf
輸出：預設與報告同名的 .pdf
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MM_TO_PX = 96 / 25.4
A4 = (210.0, 297.0)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="HTML 報告 → PDF")
    ap.add_argument("html", help="報告 HTML 路徑")
    ap.add_argument("-o", "--output", help="輸出 PDF（預設與 HTML 同名）")
    ap.add_argument("--portrait", action="store_true", help="A4 直式（預設 A4 橫式）")
    ap.add_argument("--margin", type=float, default=10.0, help="頁邊距（mm，預設 10）")
    ap.add_argument("--width", type=int, help="報告的設計寬度（px）；預設自動從 HTML 讀取 main 的 max-width")
    ap.add_argument("--browser", help="指定瀏覽器執行檔（msedge.exe / chrome.exe / chromium）")
    ap.add_argument("--keep-print-html", action="store_true", help="保留列印版 HTML（除錯用）")
    return ap.parse_args()


# -----------------------------------------------------------------------------
def design_width(doc: str) -> int:
    m = re.search(r"main\s*\{[^}]*max-width\s*:\s*(\d+)px", doc)
    return int(m.group(1)) if m else 1200


def print_css(zoom: float, page_w_mm: float, page_h_mm: float, margin: float, landscape: bool) -> str:
    usable_h_px = (page_h_mm - 2 * margin) * MM_TO_PX / zoom  # 縮放前的 CSS px
    return f"""
<style id="pdf-export">
@page {{ size: A4 {'landscape' if landscape else 'portrait'}; margin: {margin}mm; }}
html {{ zoom: {zoom:.4f}; }}
* {{ -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }}
body {{ background: #fff !important; }}
main {{ padding-top: 0 !important; padding-bottom: 0 !important; }}
/* 導覽列、互動元件 */
nav.top, .lightbox, .seg, footer {{ display: none !important; }}
[style*="position:sticky"], .params, .card.params {{ position: static !important; }}
/* 實驗報告：展開所有分頁，每組一頁起 */
section.exp {{ display: block !important; }}
section.exp + section.exp {{ break-before: page; }}
/* 不可跨頁切開的單位 */
img, figure, .fig, .kpi, .verdict, li.step, tr, .tt-chips, .chips, .pills, .stat, .stats,
.params, .flow-legend, .barwrap, .mini, pre, .hs-grid > *, .row > *, .grid2 > * {{ break-inside: avoid; page-break-inside: avoid; }}
h1, h2, h3, h4, .block-title, .block-sub, header {{ break-after: avoid; page-break-after: avoid; }}
thead {{ display: table-header-group; }}
/* 單張圖不超過一頁高（扣掉標題空間） */
img {{ max-height: {usable_h_px * 0.88:.0f}px !important; width: auto !important; max-width: 100% !important;
       height: auto !important; object-fit: contain; display: block; margin: 0 auto; }}
figure img {{ max-height: {usable_h_px * 0.82:.0f}px !important; }}
/* 實驗首頁：地圖與超參數卡並排，整塊不可拆開；地圖高度留空間給標題列 */
.map-row {{ break-inside: avoid; page-break-inside: avoid; }}
.map-row img {{ max-height: {usable_h_px * 0.60:.0f}px !important; }}
.params table td, .params table th {{ padding-top: 3px !important; padding-bottom: 3px !important; }}
/* 寬扁的時間序列圖：一頁放兩張 */
figure.ts img {{ max-height: {usable_h_px * 0.36:.0f}px !important; }}
figure.ts {{ margin-bottom: 8px !important; }}
/* 表格不被裁切：允許換行 */
.card {{ overflow: visible !important; box-shadow: none !important; }}
.ftable-wrap, .table-wrap {{ overflow: visible !important; }}
/* 寬表格（螢幕上可左右捲動）→ 紙上縮小字級、允許換行，不超出頁寬 */
table {{ max-width: 100% !important; }}
.ftable, .ov-table {{ white-space: normal !important; font-size: 11px !important; width: 100% !important; }}
.ftable th, .ftable td {{ padding: 5px 6px !important; white-space: normal !important; overflow-wrap: break-word; }}
.ftable td.fname, .ftable td:first-child {{ white-space: nowrap !important; }}
.ftable td.num, .ov-table td.num {{ white-space: nowrap !important; }}
.ftable td.comp {{ min-width: 90px !important; }}
details > *:not(summary) {{ display: block; }}
</style>"""


def make_print_html(src: Path, landscape: bool, margin: float, width: int | None) -> tuple[Path, dict]:
    doc = src.read_text(encoding="utf-8")
    page_w, page_h = (A4[1], A4[0]) if landscape else A4
    usable_w_px = (page_w - 2 * margin) * MM_TO_PX
    dw = width or design_width(doc)
    zoom = min(1.0, usable_w_px / dw)
    # 展開實驗報告的所有分頁（section.exp 的 hidden 屬性）；舊版 ensemble 時間序列維持隱藏
    doc = re.sub(r'(<section class="exp"[^>]*?)\s+hidden(\s*>)', r"\1\2", doc)
    # <details> 一律展開
    doc = re.sub(r"<details(?![^>]*\bopen\b)", "<details open", doc)
    # 圖片不要延遲載入（無頭列印時 lazy 圖可能還沒載入）
    doc = doc.replace(' loading="lazy"', "")
    css = print_css(zoom, page_w, page_h, margin, landscape)
    doc = doc.replace("</head>", css + "\n</head>", 1) if "</head>" in doc else css + doc
    # 拿掉頁面腳本（導覽、切換等互動功能在 PDF 中無用，也避免它把分頁再藏起來）
    doc = re.sub(r"<script\b[^>]*>.*?</script>", "", doc, flags=re.S)
    # 列印前把仍比容器寬的表格 / 區塊等比例縮小（欄寬要排版後才知道，只能在瀏覽器裡量）
    fit = """<script>
(function(){
  function fit(){
    document.querySelectorAll('table, pre').forEach(function(el){
      var p = el.parentElement; if(!p) return;
      var avail = p.clientWidth, need = el.scrollWidth;
      if (avail > 0 && need > avail + 2) { el.style.zoom = (avail / need).toFixed(4); }
    });
  }
  if (document.readyState === 'complete') fit(); else window.addEventListener('load', fit);
})();
</script>"""
    doc = doc.replace("</body>", fit + "\n</body>", 1) if "</body>" in doc else doc + fit
    out = src.with_name(src.stem + ".__print__.html")
    out.write_text(doc, encoding="utf-8")
    return out, {"zoom": zoom, "design_width": dw, "page": f"A4 {'landscape' if landscape else 'portrait'}"}


# -----------------------------------------------------------------------------
def find_browser(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    cands = []
    if os.name == "nt":
        for base in (os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), os.environ.get("ProgramFiles", r"C:\Program Files"),
                     os.environ.get("LOCALAPPDATA", "")):
            cands += [Path(base) / "Microsoft/Edge/Application/msedge.exe", Path(base) / "Google/Chrome/Application/chrome.exe"]
    elif sys.platform == "darwin":
        cands += [Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
                  Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")]
    for c in cands:
        if c and Path(c).exists():
            return str(c)
    for name in ("msedge", "microsoft-edge", "google-chrome", "chromium", "chromium-browser", "chrome"):
        p = shutil.which(name)
        if p:
            return p
    return None


def render_playwright(html_path: Path, pdf: Path, landscape: bool, margin: float) -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page()
            pg.goto(html_path.resolve().as_uri(), wait_until="networkidle", timeout=180_000)
            pg.pdf(path=str(pdf), format="A4", landscape=landscape, print_background=True, prefer_css_page_size=True,
                   margin={k: f"{margin}mm" for k in ("top", "bottom", "left", "right")})
            b.close()
        return True
    except Exception as e:  # noqa: BLE001  （例如 Playwright 已安裝但沒有下載瀏覽器）
        print(f"  Playwright 無法使用（{type(e).__name__}: {e}），改用系統瀏覽器")
        return False


def render_browser(exe: str, html_path: Path, pdf: Path) -> None:
    with tempfile.TemporaryDirectory() as prof:
        cmd = [exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
               f"--user-data-dir={prof}", "--no-pdf-header-footer", "--print-to-pdf-no-header",
               "--run-all-compositor-stages-before-draw", "--virtual-time-budget=30000",
               f"--print-to-pdf={pdf}", html_path.resolve().as_uri()]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if not pdf.exists() or pdf.stat().st_size == 0:
            # 舊版瀏覽器不認得 --headless=new
            cmd[1] = "--headless"
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if not pdf.exists() or pdf.stat().st_size == 0:
            raise RuntimeError(f"瀏覽器沒有產生 PDF：{r.stderr[-800:]}")


def main() -> None:
    args = parse_args()
    src = Path(args.html).resolve()
    if not src.exists():
        sys.exit(f"找不到 {src}")
    pdf = Path(args.output).resolve() if args.output else src.with_suffix(".pdf")
    landscape = not args.portrait
    t0 = time.time()
    ph, info = make_print_html(src, landscape, args.margin, args.width)
    print(f"列印版：{info['page']}，報告寬 {info['design_width']}px → 縮放 {info['zoom']:.2f}")
    try:
        if pdf.exists():
            pdf.unlink()
        if render_playwright(ph, pdf, landscape, args.margin):
            how = "Playwright"
        else:
            exe = find_browser(args.browser)
            if not exe:
                sys.exit("找不到 Microsoft Edge / Google Chrome；請用 --browser 指定瀏覽器執行檔，或 pip install playwright && playwright install chromium")
            render_browser(exe, ph, pdf)
            how = Path(exe).name
    finally:
        if not args.keep_print_html:
            ph.unlink(missing_ok=True)
    pages = len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes()))
    print(f"已輸出 PDF：{pdf}（{pages} 頁、{pdf.stat().st_size / 1e6:.1f} MB，{how}，{time.time() - t0:.0f} 秒）")
    print(f"PDF={pdf}")


if __name__ == "__main__":
    main()
