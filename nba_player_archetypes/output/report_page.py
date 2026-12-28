"""The self-contained HTML report. All text that comes from data is inserted as text, never as HTML."""
import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name("report_template.html")


def write_report_page(page, path):
    data = json.dumps(page, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    path.write_text(TEMPLATE.read_text().replace("__REPORT_DATA__", data))
