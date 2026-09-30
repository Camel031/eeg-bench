"""A spec can pin the data manifest it expects, and other data is refused before any recording is read.

execution.expected_data_manifest holds the 24-character manifest digest that
eegbench check prints. The plan compares it with the manifest it computes and
refuses a mismatch before loading, naming both digests. The pin is a check,
not part of what was run: it is left out of the fingerprint, so a pinned and
an unpinned run of the same data share their experiment and run keys, and it
is written into the resolved spec only when set, so the resolved spec of a
record written before the field existed is unchanged.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from conftest import synthetic_spec
from eegbench.cli import main
from eegbench.datasets.base import manifest_digest
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.errors import CapabilityError, SpecError
from eegbench.record import ResultRecord
from eegbench.runner import plan, run
from eegbench.spec import load_spec_file, resolve_spec
from eegbench.spec.schema import PLAIN_SCHEMAS
from eegbench.spec.yaml_io import load_yaml
from eegbench.verify import verify_record

PIN = "execution.expected_data_manifest"


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _spec(pin: Any = "unset", **dataset: Any) -> dict[str, Any]:
    """A tiny synthetic spec, pinned when pin is given."""
    spec = synthetic_spec(
        dataset={"n_subjects": 2, "n_trials": 4, "epochs_per_trial": 8, **dataset},
        model={"id": "random_forest", "n_estimators": 5},
    )
    if pin != "unset":
        spec["execution"] = {**spec["execution"], "expected_data_manifest": pin}
    return spec


def _digest(**dataset: Any) -> str:
    return plan(resolve_spec(_spec(**dataset))).fingerprint.fields["data.manifest"]


def test_a_pin_equal_to_the_data_manifest_lets_the_plan_through(no_loading: None) -> None:
    digest = _digest()
    pinned = plan(resolve_spec(_spec(pin=digest)))
    assert pinned.fingerprint.fields["data.manifest"] == digest


def test_a_pin_written_for_other_data_is_refused_before_any_recording_is_read(no_loading: None) -> None:
    written_for = _digest(seed=0)
    found = _digest(seed=1)
    assert written_for != found
    with pytest.raises(CapabilityError) as refusal:
        plan(resolve_spec(_spec(pin=written_for, seed=1)))
    message = str(refusal.value)
    assert written_for in message and found in message
    assert PIN in message and "eegbench check" in message


def test_the_pin_leaves_the_experiment_and_run_keys_unchanged(no_loading: None) -> None:
    bare = plan(resolve_spec(_spec()))
    pinned = plan(resolve_spec(_spec(pin=bare.fingerprint.fields["data.manifest"])))
    assert (pinned.fingerprint.experiment, pinned.fingerprint.run) == (bare.fingerprint.experiment, bare.fingerprint.run)
    assert not any(path.startswith(PIN) for path in pinned.fingerprint.fields)


def test_the_resolved_spec_carries_the_pin_only_when_one_is_set() -> None:
    digest = "0123456789abcdef01234567"
    assert "expected_data_manifest" not in resolve_spec(_spec()).sections["execution"]
    assert "expected_data_manifest" not in resolve_spec(_spec(pin=None)).sections["execution"]
    assert resolve_spec(_spec(pin=digest)).sections["execution"]["expected_data_manifest"] == digest


@pytest.mark.parametrize(
    "pin",
    [
        pytest.param("0123456789abcdef0123456", id="23-characters"),
        pytest.param("0123456789abcdef012345678", id="25-characters"),
        pytest.param("0123456789ABCDEF01234567", id="upper-case"),
        pytest.param("0123456789abcdef0123456g", id="not-hexadecimal"),
        pytest.param(" 123456789abcdef01234567", id="leading-space"),
        pytest.param(123456789012345678901234, id="a-number"),
    ],
)
def test_a_malformed_pin_is_refused_while_resolving(pin: Any) -> None:
    with pytest.raises(SpecError, match=re.escape(PIN)):
        resolve_spec(_spec(pin=pin))


def test_the_pin_format_is_the_format_of_the_manifest_digest() -> None:
    pattern = PLAIN_SCHEMAS["execution"]["expected_data_manifest"].pattern
    assert pattern is not None
    for rows in ([{"subject_id": 1, "session_id": 1, "sha256": "x"}], SyntheticAdapter().manifest()):
        assert re.fullmatch(pattern, manifest_digest(rows))


def test_eegbench_check_prints_a_line_that_pins_the_data_when_pasted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(_spec()), encoding="utf-8")
    assert main(["check", str(path)]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if "expected_data_manifest:" in line]
    assert len(lines) == 1
    pasted = load_yaml(lines[0].strip())
    digest = _digest()
    assert pasted == {"expected_data_manifest": digest}

    spec = _spec()
    spec["execution"].update(pasted)
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    assert plan(load_spec_file(path)).fingerprint.fields["data.manifest"] == digest


def test_a_pinned_record_keeps_its_pin_loads_and_reproduces(tmp_path: Path) -> None:
    digest = _digest()
    record = run(resolve_spec(_spec(pin=digest)))
    saved = ResultRecord.load(record.save(tmp_path / "pinned.json"))
    assert saved.spec["execution"]["expected_data_manifest"] == digest
    report = verify_record(saved)
    assert report.reproduced, report.explain()
