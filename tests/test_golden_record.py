"""A saved record from an earlier build has to stay readable and reproducible.

The golden record was produced by tests/golden/make_golden.py from
tests/golden/synthetic_tiny.yaml. If this fails after a change, either the
change moved numbers or the record schema without meaning to, or it meant to
and the golden record has to be regenerated deliberately.
"""
from __future__ import annotations

from pathlib import Path

from eegbench.record import SCHEMA_VERSION, ResultRecord
from eegbench.spec import load_spec_file
from eegbench.verify import verify_record

GOLDEN = Path(__file__).resolve().parent / "golden"


def test_the_golden_record_loads_under_the_current_schema() -> None:
    record = ResultRecord.load(GOLDEN / "synthetic_tiny.json")
    assert record.schema_version == SCHEMA_VERSION
    assert len(record.folds) == 2 * 6


def test_the_golden_record_was_produced_by_the_spec_next_to_it() -> None:
    record = ResultRecord.load(GOLDEN / "synthetic_tiny.json")
    spec = load_spec_file(GOLDEN / "synthetic_tiny.yaml")
    assert record.spec == spec.as_dict()


def test_the_golden_record_reproduces_fold_for_fold() -> None:
    report = verify_record(ResultRecord.load(GOLDEN / "synthetic_tiny.json"))
    assert report.reproduced, report.explain()
