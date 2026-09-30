"""A dashboard that reads saved records, reuses the comparison engine, and cannot be broken out of its page."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import synthetic_spec
from eegbench.cli import main
from eegbench.compare_records import compare_records
from eegbench.dashboard import PLACEHOLDER, build_payload, collect_records, render_dashboard
from eegbench.errors import RecordError
from eegbench.record import ResultRecord
from eegbench.registry import REGISTRY
from eegbench.runner import run
from eegbench.spec import resolve_spec


def _verification_spec() -> dict[str, Any]:
    return {
        "run": {"name": "verification"},
        "dataset": {"id": "synthetic", "n_subjects": 6, "n_sessions": 2, "n_trials": 3, "epochs_per_trial": 10,
                    "n_channels": 4, "subject_signature": 0.2, "effect_size": 0.0, "label_level": "subject",
                    "seed": 3},
        "features": {"id": "de_stft"},
        "protocol": {"id": "verification_gallery", "gallery_subjects": [1, 2, 3, 4, 5], "training_subjects": [6]},
        "task": {"id": "verification", "enrol_session": 1, "probe_session": 2, "probe_k": 5},
        "model": {"id": "cosine", "center": "training_mean"},
        "seeds": {"model": [0, 1]},
        "execution": {"n_jobs": 1},
    }


@pytest.fixture(scope="module")
def records_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two runs on one axis, one run on other data, and a verification run, saved in file order."""
    directory = tmp_path_factory.mktemp("records")
    specs = [
        synthetic_spec(model={"id": "random_forest", "n_estimators": 5}, seeds={"model": [1, 2]}),
        synthetic_spec(model={"id": "random_forest", "n_estimators": 15}, seeds={"model": [1, 2]}),
        synthetic_spec(dataset={"seed": 9}, seeds={"model": [1, 2]}),
        _verification_spec(),
    ]
    for position, spec in enumerate(specs, start=1):
        run(resolve_spec(spec)).save(directory / f"{position}_record.json")
    return directory


@pytest.fixture(scope="module")
def loaded(records_dir: Path) -> list[tuple[Path, ResultRecord]]:
    found, unreadable = collect_records([records_dir])
    assert not unreadable
    return found


@pytest.fixture(scope="module")
def payload(loaded: list[tuple[Path, ResultRecord]]) -> dict[str, Any]:
    return build_payload(loaded, sources=["records"], paired_n=200)


def _task(record: ResultRecord) -> Any:
    params = {key: value for key, value in record.spec["task"].items() if key != "id"}
    task = REGISTRY.build("task", record.spec["task"]["id"], params)
    task.adopt_record_context(record.derived)
    return task


def test_records_are_found_in_file_order_and_each_file_once(records_dir: Path) -> None:
    found, unreadable = collect_records([records_dir, records_dir / "2_record.json"])
    assert [path.name for path, _ in found] == ["1_record.json", "2_record.json", "3_record.json", "4_record.json"]
    assert unreadable == []


def test_a_missing_path_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RecordError, match="does not exist"):
        collect_records([tmp_path / "nowhere"])


def test_pooled_fold_values_weighted_by_units_give_back_every_run(loaded: list[tuple[Path, ResultRecord]]) -> None:
    record = loaded[0][1]
    folds = _task(record).fold_values(record.folds)
    assert len(folds) == len(record.folds)
    for label, value in record.summary["per_run"].items():
        cells = [(fold, cell) for fold, cell in zip(record.folds, folds)
                 if cell["run"] == label and cell["value"] is not None]
        units = sum(cell["n_units"] for _, cell in cells)
        assert sum(cell["value"] * cell["n_units"] for _, cell in cells) / units == pytest.approx(value)


def test_per_fold_mean_values_average_to_every_run() -> None:
    spec = synthetic_spec(task={"id": "classification", "aggregation": "per_fold_mean",
                                "metric": "balanced_accuracy", "coverage": {"skip_after_boundary_sec": 2}})
    record = run(resolve_spec(spec))
    folds = _task(record).fold_values(record.folds)
    for label, value in record.summary["per_run"].items():
        values = [cell["value"] for cell in folds if cell["run"] == label and cell["value"] is not None]
        assert sum(values) / len(values) == pytest.approx(value)


def test_verification_fold_values_are_the_eer_of_each_run(loaded: list[tuple[Path, ResultRecord]]) -> None:
    record = loaded[3][1]
    folds = _task(record).fold_values(record.folds)
    assert {cell["run"]: cell["value"] for cell in folds} == pytest.approx(record.summary["per_run"])


def _regression_spec() -> dict[str, Any]:
    return {
        "run": {"name": "regression"},
        "dataset": {"id": "synthetic", "n_subjects": 3, "n_sessions": 2, "n_trials": 6, "epochs_per_trial": 6,
                    "n_channels": 3, "effect_size": 1.0, "seed": 0, "target": "label"},
        "features": {"id": "de_stft"},
        "protocol": {"id": "within_subject_cross_session"},
        "task": {"id": "regression"},
        "model": {"id": "ridge"},
        "seeds": {"model": [0]},
        "execution": {"n_jobs": 1},
    }


def test_a_regression_record_carries_the_mae_of_each_fold_and_of_each_run(tmp_path: Path) -> None:
    record = run(resolve_spec(_regression_spec()))
    record.save(tmp_path / "regression.json")
    found, unreadable = collect_records([tmp_path])
    assert not unreadable
    (entry,) = build_payload(found, sources=["records"], paired_n=50)["records"]
    assert entry["task"]["id"] == "regression" and entry["task"]["metric"] == "mae"
    assert entry["task"]["higher_is_better"] is False
    assert entry["summary"]["per_run"] == pytest.approx(record.summary["per_run"])
    assert "confusion_per_run" not in entry["summary"]
    for fold, saved in zip(entry["folds"], record.folds, strict=True):
        scored = np.asarray(saved.rows["scored"], dtype=bool)
        errors = np.abs(np.asarray(saved.rows["y_true"])[scored] - np.asarray(saved.rows["y_pred"])[scored])
        assert fold["value"] == pytest.approx(float(errors.mean()))
        assert fold["n_units"] == int(scored.sum())


def test_the_run_view_gives_a_regression_record_its_own_panel_instead_of_the_confusion_matrix() -> None:
    import eegbench.dashboard.page as page

    template = page._template()
    assert "function regressionPanel(r)" in template
    dispatch = template.split("function viewRun(id)", 1)[1].split("timingPanel(r)", 1)[0]
    assert 't === "regression" ? regressionPanel(r)' in dispatch
    assert 'mae: "Mean absolute error (MAE)"' in template and 'pearson: "Pearson r"' in template


def _page_function(template: str, name: str) -> str:
    """The source of one top-level function of the page script, up to the next top-level function."""
    start = template.index(f"\nfunction {name}(")
    end = template.find("\nfunction ", start + 1)
    return template[start:end]


def test_the_regression_panel_keeps_no_copy_of_the_per_fold_values_that_could_drop_an_unscored_fold() -> None:
    import eegbench.dashboard.page as page

    template = page._template()
    regression = _page_function(template, "regressionPanel")
    assert "r.folds" not in regression and "per_run" not in regression
    # the per-fold values panel the run view shows beside it keeps every fold, one without a value included
    assert "const folds = asArr(r.folds).filter(isObj);" in _page_function(template, "foldStripPanel")
    dispatch = template.split("function viewRun(id)", 1)[1].split("timingPanel(r)", 1)[0]
    assert 't === "verification" ? verificationPanel(r) : foldStripPanel(r)' in dispatch


def test_the_run_view_gives_an_identification_record_its_own_panel_and_names_its_metric() -> None:
    import eegbench.dashboard.page as page

    template = page._template()
    dispatch = template.split("function viewRun(id)", 1)[1].split("timingPanel(r)", 1)[0]
    assert 't === "identification" ? identificationPanel(r)' in dispatch
    assert "function identificationPanel(r)" in template
    names = _page_function(template, "metricName")
    assert 'rank1: "Rank-1 accuracy"' in names and '"Top-"' in names


def test_the_task_panels_leave_the_aggregation_note_to_the_headline_card_so_the_run_view_shows_it_once() -> None:
    import eegbench.dashboard.page as page

    template = page._template()
    assert "s.aggregation_note" in _page_function(template, "heroCard")
    for name in ("regressionPanel", "identificationPanel"):
        assert "aggregation_note" not in _page_function(template, name), name


def test_the_leak_card_says_when_its_accuracy_is_a_mean_over_control_seeds() -> None:
    import eegbench.dashboard.page as page

    leak = _page_function(page._template(), "leakControlRows")
    assert '"Mean accuracy over " + accuracies.length + " control seeds"' in leak


def test_groups_and_differences_come_from_the_comparison_engine(
    loaded: list[tuple[Path, ResultRecord]], payload: dict[str, Any]
) -> None:
    engine = compare_records([record for _, record in loaded], [path.name for path, _ in loaded], paired_n=200)
    ids = [record["id"] for record in payload["records"]]
    assert [group["members"] for group in payload["groups"]] == [[ids[i] for i in group] for group in engine.groups]
    pairs = {(pair["left"], pair["right"]): pair for pair in payload["pairs"]}
    assert len(pairs) == len(engine.pairs) == 6
    axis = pairs[("r1", "r2")]
    assert axis["comparable"] is True
    assert {(d["path"], d["kind"]) for d in axis["differences"]} >= {("model.n_estimators", "axis")}
    assert axis["difference"] == pytest.approx(engine.pairs[0].difference)
    refused = pairs[("r1", "r3")]
    assert refused["comparable"] is False
    seed = next(d for d in refused["differences"] if d["path"] == "dataset.seed")
    assert (seed["kind"], seed["left"], seed["right"]) == ("blocking", 0, 9)
    unset = next(d for d in pairs[("r1", "r4")]["differences"] if d["path"] == "task.enrol_session")
    assert (unset["left_set"], unset["right_set"], unset["left"]) == (False, True, None)


def test_every_record_entry_carries_what_the_views_need(payload: dict[str, Any]) -> None:
    first, verification = payload["records"][0], payload["records"][3]
    assert first["task"] == {"id": "classification", "family": "predictor", "metric": "accuracy",
                             "higher_is_better": True, "chance": pytest.approx(1 / 3)}
    assert verification["task"]["higher_is_better"] is False and verification["task"]["chance"] == 0.5
    assert first["keys"]["run"] and first["tiers"]["dataset.seed"] == 1
    fold = first["folds"][0]
    assert {"fold_id", "run", "seed", "control_seed", "kind", "train", "test", "meta", "value", "n_units"} <= set(fold)
    assert "rows" not in fold
    scores = verification["folds"][0]["scores"]
    assert len(scores["edges"]) == len(scores["genuine"]) + 1 == len(scores["impostor"]) + 1
    assert sum(scores["genuine"]) == verification["folds"][0]["n_genuine"]


def test_group_common_ground_holds_only_tier_one_fields_shared_by_every_member(payload: dict[str, Any]) -> None:
    records = {record["id"]: record for record in payload["records"]}
    for group in payload["groups"]:
        for path, value in group["common_ground"].items():
            assert all(records[member]["tiers"][path] == 1 for member in group["members"])
            assert all(records[member]["fields"][path] == value for member in group["members"])


def test_a_sweep_axis_is_a_tier_two_field_that_varies_inside_a_group(payload: dict[str, Any]) -> None:
    sweeps = {sweep["group"]: sweep for sweep in payload["sweeps"]}
    group = next(g for g in payload["groups"] if g["members"] == ["r1", "r2"])
    axes = {axis["path"]: axis for axis in sweeps[group["id"]]["axes"]}
    assert axes["model.n_estimators"]["values"] == {"r1": 5, "r2": 15}
    assert not any(path.startswith("derived.") for path in axes)
    assert all(len(g["members"]) > 1 for g in payload["groups"] if g["id"] in sweeps)


def test_the_payload_is_plain_json_without_non_finite_numbers(payload: dict[str, Any]) -> None:
    json.dumps(payload, allow_nan=False)


def _injected(html: str) -> Any:
    line = next(line for line in html.splitlines() if line.strip().startswith("const DATA = "))
    text = line.strip()[len("const DATA = "):]
    assert text.endswith(";")
    return json.loads(text[:-1])


def test_record_text_cannot_close_the_script_block(payload: dict[str, Any]) -> None:
    hostile = json.loads(json.dumps(payload))
    separators = chr(0x2028) + chr(0x2029)
    hostile["records"][0]["description"] = f"</script><script>alert(1)</script> <!-- & {separators} end"
    html = render_dashboard(hostile)
    assert "</script><script>alert(1)" not in html
    assert "<!--" not in html.split("const DATA = ", 1)[1].split("</script>", 1)[0]
    assert chr(0x2028) not in html and chr(0x2029) not in html
    assert _injected(html)["records"][0]["description"] == hostile["records"][0]["description"]


def test_the_template_is_filled_exactly_once(payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    html = render_dashboard(payload)
    assert PLACEHOLDER not in html
    assert _injected(html)["version"] == 1
    import eegbench.dashboard.page as page

    monkeypatch.setattr(page, "_template", lambda: f"<script>const DATA = {PLACEHOLDER};{PLACEHOLDER}</script>")
    with pytest.raises(RuntimeError, match="exactly once"):
        render_dashboard(payload)


def test_the_cli_writes_one_page_next_to_a_directory_of_records(records_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "board.html"
    assert main(["dashboard", str(records_dir), "--out", str(out), "--paired-n", "50"]) == 0
    printed = capsys.readouterr().out
    assert "4 record(s) in 3 comparability group(s)" in printed and str(out) in printed
    assert _injected(out.read_text(encoding="utf-8"))["records"][3]["task"]["id"] == "verification"


def test_the_default_page_goes_into_the_records_directory(tmp_path: Path, loaded: list[tuple[Path, ResultRecord]]) -> None:
    loaded[0][1].save(tmp_path / "only.json")
    assert main(["dashboard", str(tmp_path), "--paired-n", "50"]) == 0
    assert (tmp_path / "dashboard.html").is_file()
    assert main(["dashboard", str(tmp_path / "only.json"), "--paired-n", "50"]) == 0


def test_an_unreadable_file_is_named_skipped_and_reported_in_the_page(
    tmp_path: Path, loaded: list[tuple[Path, ResultRecord]], capsys: pytest.CaptureFixture[str]
) -> None:
    loaded[0][1].save(tmp_path / "good.json")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert main(["dashboard", str(tmp_path), "--paired-n", "50"]) == 1
    printed = capsys.readouterr().out
    assert "note" in printed and "broken.json" in printed
    page = _injected((tmp_path / "dashboard.html").read_text(encoding="utf-8"))
    assert [Path(item["path"]).name for item in page["unreadable"]] == ["broken.json"]
    assert len(page["records"]) == 1


def test_a_dashboard_with_no_readable_record_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["dashboard", str(tmp_path)]) == 2
    assert capsys.readouterr().err.startswith("refused:")
    assert not (tmp_path / "dashboard.html").exists()


def test_the_output_must_be_an_html_file_so_a_record_is_never_replaced(records_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = records_dir / "1_record.json"
    before = target.read_bytes()
    with pytest.raises(SystemExit) as stopped:
        main(["dashboard", str(records_dir), "--out", str(target)])
    assert stopped.value.code == 3
    assert ".html" in capsys.readouterr().err
    assert target.read_bytes() == before


def test_an_output_path_that_cannot_be_written_is_refused(records_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["dashboard", str(records_dir), "--out", str(tmp_path / "missing" / "board.html"), "--paired-n", "50"]) == 2
    assert "refused:" in capsys.readouterr().err
