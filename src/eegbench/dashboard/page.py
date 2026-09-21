"""The page: the payload injected into the HTML template, written in one move.

The template holds the literal PLACEHOLDER once, as the value of `const DATA`.
The payload goes in as JSON with `<`, `>`, `&`, U+2028 and U+2029 escaped, so
no string from a record can end the script block or open a comment, and it is
refused with NaN or Infinity in it, so the page never parses a number that JSON
does not have.
"""
from __future__ import annotations

import contextlib
import json
import os
from importlib import resources
from pathlib import Path
from typing import Any, Mapping

from eegbench.errors import EegBenchRefusal

PLACEHOLDER = "/*__EEGBENCH_DASHBOARD__*/null"
_ESCAPES = {ord(character): f"\\u{ord(character):04x}" for character in ("<", ">", "&", chr(0x2028), chr(0x2029))}


def _template() -> str:
    return resources.files("eegbench.dashboard").joinpath("template.html").read_text(encoding="utf-8")


def payload_literal(payload: Mapping[str, Any]) -> str:
    """The payload as compact JSON that is also a script literal nothing inside can break out of."""
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).translate(_ESCAPES)


def render_dashboard(payload: Mapping[str, Any]) -> str:
    template = _template()
    count = template.count(PLACEHOLDER)
    if count != 1:
        raise RuntimeError(f"the dashboard template must hold its data placeholder exactly once, found {count}")
    return template.replace(PLACEHOLDER, payload_literal(payload))


def check_page_path(path: Path) -> None:
    """Refuse a page path that cannot be written, before any record is summarised."""
    if path.is_dir():
        raise EegBenchRefusal(f"{path} is a directory, so the dashboard cannot be written there")
    if not path.parent.is_dir():
        raise EegBenchRefusal(f"{path.parent} is not a directory, so the dashboard {path.name} cannot be written there")


def write_dashboard(payload: Mapping[str, Any], path: Path) -> Path:
    """Write the page beside its final name and move it into place, so a reader never opens half a page.

    An existing page is replaced: a dashboard is a view that can be rebuilt from
    the records at any time, and the CLI only accepts a path ending in .html.
    """
    check_page_path(path)
    html = render_dashboard(payload)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(html, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    except OSError as error:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise EegBenchRefusal(f"the dashboard {path} cannot be written: {error}") from None
    return path
