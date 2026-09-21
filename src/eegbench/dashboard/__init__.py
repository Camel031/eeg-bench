"""A single-file dashboard over saved result records.

Records are read with ResultRecord.load, grouped and compared by the comparison
engine itself, and summarised into one JSON payload that is injected into an
HTML template. The page needs no server and loads nothing from the network, so
it can be opened from a lab share. Nothing is refitted: per-fold values come
from the stored predictions through the task that scored them.
"""
from eegbench.dashboard.page import PLACEHOLDER, check_page_path, render_dashboard, write_dashboard
from eegbench.dashboard.payload import build_payload, collect_records

__all__ = [
    "PLACEHOLDER",
    "build_payload",
    "check_page_path",
    "collect_records",
    "render_dashboard",
    "write_dashboard",
]
