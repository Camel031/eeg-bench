"""Regenerate the golden record.

    .venv/Scripts/python.exe tests/golden/make_golden.py

tests/test_golden_record.py reruns synthetic_tiny.yaml and requires the saved
record to load under the current schema and every fold to reproduce. That
catches a change that moves numbers without anyone meaning it to, and a schema
change that would make older records unreadable. Regenerate only when a change
is meant to do one of those, and say so where the change is described.
"""
from __future__ import annotations

from pathlib import Path

from eegbench.runner import run
from eegbench.spec import load_spec_file

HERE = Path(__file__).resolve().parent
SPEC = HERE / "synthetic_tiny.yaml"
RECORD = HERE / "synthetic_tiny.json"


def main() -> None:
    record = run(load_spec_file(SPEC))
    record.save(RECORD, overwrite=True)
    print(f"wrote {RECORD} ({record.summary['metric']} {record.summary['value']})")


if __name__ == "__main__":
    main()
