"""Static ``index.html`` gallery of all pairs: overlay, verdict, status and reason.

Self-contained (inline CSS, no scripts, relative links), so it opens offline from the
output directory and works as the demo page.
"""

from collections import Counter
from html import escape
from pathlib import Path

from roi.contracts import AlignStatus
from roi.io import RESULTS_FILENAME, PairRecord
from roi.visualize import OVERLAY_FILENAME

GALLERY_FILENAME = "index.html"

_STYLE = """
:root { --bg: #f6f7f9; --card: #fff; --text: #1d2125; --muted: #5b6570; --line: #dde1e6;
        --change: #c62828; --clear: #2e7d32; --ok: #2e7d32; --uncertain: #b26a00;
        --failed: #6b7280; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #15181c; --card: #1f2328; --text: #e6e8eb; --muted: #9aa4ae;
          --line: #333a42; --change: #ef5350; --clear: #66bb6a; --ok: #66bb6a;
          --uncertain: #ffb74d; --failed: #9aa4ae; }
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 16px; background: var(--bg); color: var(--text);
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { max-width: 1400px; margin: 0 auto 20px; }
h1 { margin: 0 0 4px; font-size: 24px; }
.summary { color: var(--muted); margin: 0; }
main { max-width: 1400px; margin: 0 auto; display: grid; gap: 16px;
       grid-template-columns: repeat(auto-fill, minmax(min(100%, 420px), 1fr)); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
        overflow: hidden; }
.card img { display: block; width: 100%; height: auto; }
.placeholder { aspect-ratio: 16 / 11; display: grid; place-items: center;
               color: var(--muted); background: var(--line); }
.meta { padding: 12px 14px 14px; }
.meta h2 { margin: 0 0 6px; font-size: 17px; font-family: ui-monospace, monospace; }
.badges { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }
.badge { font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
         border: 1px solid currentColor; }
.change { color: var(--change); } .clear { color: var(--clear); }
.ok { color: var(--ok); } .uncertain { color: var(--uncertain); }
.failed { color: var(--failed); }
.numbers, .reason, .links { margin: 4px 0 0; color: var(--muted); font-size: 13px; }
a { color: inherit; }
"""


def write_gallery(out_dir: Path, records: list[PairRecord] | tuple[PairRecord, ...]) -> Path:
    """Write ``<out_dir>/index.html`` for ``records`` and return its path."""
    out_dir = Path(out_dir)
    cards = "\n".join(_card(out_dir, record) for record in records)
    page = (
        "<!doctype html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
        f"<title>Reality or Illusion</title>\n<style>{_STYLE}</style>\n</head>\n<body>\n"
        f"<header><h1>Reality or Illusion</h1>{_summary(records)}</header>\n"
        f"<main>\n{cards}\n</main>\n</body>\n</html>\n"
    )
    path = out_dir / GALLERY_FILENAME
    path.write_text(page, encoding="utf-8")
    return path


def _summary(records: list[PairRecord] | tuple[PairRecord, ...]) -> str:
    changed = sum(record.has_change for record in records)
    statuses = Counter(record.status for record in records)
    status_text = ", ".join(f"{statuses[status]} {status.value}" for status in AlignStatus)
    return (
        f"<p class='summary'>{len(records)} pairs · {changed} with change · "
        f"{len(records) - changed} without · {status_text} · "
        f"<a href='{RESULTS_FILENAME}'>{RESULTS_FILENAME}</a></p>"
    )


def _card(out_dir: Path, record: PairRecord) -> str:
    pair_id = escape(record.id)
    overlay_rel = f"{record.id}/{OVERLAY_FILENAME}"
    if (out_dir / overlay_rel).is_file():
        src = escape(overlay_rel)
        image = (
            f"<a href='{src}'><img src=\"{src}\" alt='Overlay for {pair_id}' loading='lazy'></a>"
        )
    else:
        image = "<div class='placeholder'>No overlay</div>"

    verdict = (
        "<span class='badge change'>Change detected</span>"
        if record.has_change
        else "<span class='badge clear'>No change</span>"
    )
    status = escape(record.status.value)
    reason = f"<p class='reason'>{escape(record.reason)}</p>" if record.reason else ""
    links = ""
    if record.change_mask:
        links = (
            f"<p class='links'><a href='{escape(record.change_mask)}'>change mask</a> · "
            f"<a href='{escape(record.valid_mask)}'>valid mask</a></p>"
        )
    return (
        f"<article class='card'>{image}<div class='meta'><h2>{pair_id}</h2>"
        f"<div class='badges'>{verdict}<span class='badge {status}'>{status}</span></div>"
        f"<p class='numbers'>score {record.score:.4f} · {record.runtime_s:.2f} s</p>"
        f"{reason}{links}</div></article>"
    )
