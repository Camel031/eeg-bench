"""What the page is told before anything is submitted.

A check expands the axes, resolves every point, and says whether it would run,
whether the results directory already holds that exact run, or why the pipeline
refuses it, and which comparability group each point would join. It never runs
an experiment and never reads the data.

`admit` is the gate both spec routes pass, so the tests of what a spec may not
carry are tests of what a submission may not carry either; the routes are
tested over it in tests/test_serve_app.py.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from conftest import synthetic_spec
from eegbench.errors import SpecError
from eegbench.runner import run
from eegbench.serve.catalog import LOCKED_PATHS
from eegbench.serve.check import DEFAULT_LIMIT, admit, check, expand
from eegbench.spec import resolve_spec
from eegbench.sweep import load_sweep

TINY_DATASET = {"n_subjects": 2, "n_sessions": 2, "n_trials": 4, "epochs_per_trial": 4, "n_classes": 2}


def _spec(**sections: Any) -> dict[str, Any]:
    return synthetic_spec(
        dataset=TINY_DATASET,
        protocol={"id": "within_subject_cross_session"},
        task={"id": "classification"},
        model={"id": "random_forest", "n_estimators": 5},
        **sections,
    )


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One real record of the tiny spec, next to a file that is not a record at all."""
    directory = tmp_path_factory.mktemp("check_records")
    spec = _spec()
    run(resolve_spec(spec)).save(directory / "one.json")
    (directory / "not_a_record.json").write_text("{not json", encoding="utf-8")
    return {"spec": spec, "dir": directory}


def test_one_axis_of_three_values_gives_three_specs_that_differ_only_at_that_path() -> None:
    base = _spec()
    written = copy.deepcopy(base)
    points = expand(written, [{"path": "model.n_estimators", "values": [5, 7, 9]}])
    assert [point["model"]["n_estimators"] for point in points] == [5, 7, 9]
    for point in points:
        restored = copy.deepcopy(point)
        restored["model"]["n_estimators"] = base["model"]["n_estimators"]
        assert restored == base
    assert written == base, "expand wrote into the spec it was given"


def test_an_axis_may_name_a_field_that_the_spec_does_not_write() -> None:
    points = expand(_spec(), [{"path": "task.coverage.skip_after_boundary_sec", "values": [0, 1]}])
    assert [point["task"]["coverage"]["skip_after_boundary_sec"] for point in points] == [0, 1]


def test_a_grid_walks_every_combination_and_a_paired_check_walks_them_together() -> None:
    axes = [
        {"path": "model.n_estimators", "values": [5, 7, 9]},
        {"path": "smoother.alpha", "values": [0.05, 0.1]},
    ]
    grid = expand(_spec(), axes, "grid")
    assert len(grid) == 6
    assert sorted((point["model"]["n_estimators"], point["smoother"]["alpha"]) for point in grid) == [
        (5, 0.05), (5, 0.1), (7, 0.05), (7, 0.1), (9, 0.05), (9, 0.1)
    ]
    paired = expand(_spec(), [axes[0] | {"values": [5, 7]}, axes[1]], "paired")
    assert [(point["model"]["n_estimators"], point["smoother"]["alpha"]) for point in paired] == [
        (5, 0.05), (7, 0.1)
    ]


def test_a_paired_check_with_axes_of_unequal_lengths_is_refused() -> None:
    axes = [
        {"path": "model.n_estimators", "values": [5, 7, 9]},
        {"path": "smoother.alpha", "values": [0.05, 0.1]},
    ]
    with pytest.raises(SpecError, match="same number of values"):
        expand(_spec(), axes, "paired")
    with pytest.raises(SpecError, match="grid, paired"):
        expand(_spec(), axes, "product")


def test_no_axes_gives_the_spec_itself_as_one_point() -> None:
    assert expand(_spec(), []) == [_spec()]


def test_an_axis_the_page_may_not_offer_is_refused() -> None:
    for path in ("run.name", "execution.n_jobs", "preprocessing.pca.whiten"):
        with pytest.raises(SpecError, match="cannot be swept"):
            expand(_spec(), [{"path": path, "values": [1]}])
    with pytest.raises(SpecError, match="inside a section"):
        expand(_spec(), [{"path": "model", "values": [1]}])
    with pytest.raises(SpecError, match="at least one value"):
        expand(_spec(), [{"path": "model.n_estimators", "values": []}])
    with pytest.raises(SpecError, match="given twice"):
        expand(_spec(), [{"path": "model.n_estimators", "values": [5]}] * 2)
    with pytest.raises(SpecError, match="declared keys are path, values"):
        expand(_spec(), [{"path": "model.n_estimators", "values": [5], "mode": "grid"}])


def test_a_spec_that_names_a_file_to_extend_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="may not use extends"):
        check({**_spec(), "extends": "base.yaml"}, [], results_dir=tmp_path)
    with pytest.raises(SpecError, match="may not use extends"):
        admit({**_spec(), "extends": "base.yaml"}, [])
    with pytest.raises(SpecError, match="may not use extends"):
        expand({**_spec(), "extends": "base.yaml"}, [{"path": "model.n_estimators", "values": [5]}])


@pytest.mark.parametrize("path", sorted(LOCKED_PATHS))
def test_a_spec_that_sets_a_field_the_service_sets_itself_is_refused(tmp_path: Path, path: str) -> None:
    """Where a run caches, where it saves and where it looks for data are the service's, not a caller's."""
    section, field = path.split(".", 1)
    spec = _spec(**{section: {**_spec()[section], field: str(tmp_path / "elsewhere")}})

    with pytest.raises(SpecError, match=path) as refused:
        admit(spec, [])

    assert "not the page's to send" in str(refused.value)
    with pytest.raises(SpecError, match=path):
        check(spec, [], results_dir=tmp_path)
    with pytest.raises(SpecError, match=path):
        expand(spec, [{"path": "model.n_estimators", "values": [5]}])


def test_a_locked_field_is_refused_even_when_it_is_the_only_thing_the_section_holds(tmp_path: Path) -> None:
    """The refusal is about the field being there at all, not about the rest of the section."""
    spec = _spec(execution={"cache_dir": str(tmp_path / "far" / "away")})
    with pytest.raises(SpecError) as refused:
        admit(spec, [])
    assert "execution.cache_dir" in str(refused.value)

    named = _spec(execution={
        "n_jobs": 1, "cache_dir": "c", "results_dir": "r", "data_roots": {"synthetic": "d"}, "num_workers": 1,
    })
    with pytest.raises(SpecError) as every_one:
        admit(named, [])
    assert all(path in str(every_one.value) for path in LOCKED_PATHS)


def test_a_spec_that_does_not_set_a_locked_field_passes_the_gate(tmp_path: Path) -> None:
    """Only the locked paths are refused; the rest of the execution section is a caller's to set."""
    admitted = admit(_spec(execution={"n_jobs": 1}), [{"path": "model.n_estimators", "values": [5, 7]}])
    assert admitted["points_total"] == 2 and admitted["over_limit"] is False
    assert admitted["spec"]["execution"] == {"n_jobs": 1} and admitted["mode"] == "grid"
    assert admitted["axes"] == [{"path": "model.n_estimators", "values": [5, 7]}]
    assert check(_spec(execution={"n_jobs": 1}), [], results_dir=tmp_path)["counts"]["runnable"] == 1


def test_the_gate_refuses_an_expansion_over_the_limit_for_a_submission_and_reports_it_for_a_check() -> None:
    """A check exists to report; a submission has to be stopped, and by the same rule and the same message."""
    axes = [{"path": "model.n_estimators", "values": [5, 7, 9]}, {"path": "smoother.alpha", "values": [0.05, 0.1]}]

    reported = admit(_spec(), axes, limit=4)
    assert reported["over_limit"] is True and reported["points_total"] == 6
    assert "6 points" in reported["message"] and "limit is 4" in reported["message"]

    with pytest.raises(SpecError) as refused:
        admit(_spec(), axes, limit=4, refuse_over_limit=True)
    assert str(refused.value) == reported["message"]
    assert admit(_spec(), axes, limit=6, refuse_over_limit=True)["points_total"] == 6
    assert admit(_spec(), axes)["limit"] == DEFAULT_LIMIT


def test_the_gate_hands_back_a_copy_so_what_it_admitted_cannot_be_changed_afterwards() -> None:
    """A caller that writes into the admitted spec must not be writing into the request body."""
    spec = _spec()
    admitted = admit(spec, [])
    admitted["spec"]["model"]["n_estimators"] = 9999
    assert spec["model"]["n_estimators"] == 5


def test_a_fresh_spec_is_runnable_and_carries_the_key_of_its_spec(tmp_path: Path) -> None:
    spec = _spec()
    answer = check(spec, [], results_dir=tmp_path)
    assert answer["points_total"] == 1 and answer["over_limit"] is False
    assert answer["counts"] == {"runnable": 1, "exists": 0, "refused": 0}
    point = answer["points"][0]
    fingerprint = resolve_spec(spec).fingerprint
    assert point["status"] == "runnable" and point["record"] is None and point["reason"] is None
    assert point["spec_key"] == fingerprint.run and point["experiment_key"] == fingerprint.experiment
    assert point["record_fingerprint"] is None
    assert point["group"] == fingerprint.tier1
    assert point["name"] == "synthetic_test" and point["label"] == "base"


def test_a_point_whose_record_is_already_in_the_directory_is_reported_as_exists(saved: dict[str, Any]) -> None:
    answer = check(saved["spec"], [{"path": "model.n_estimators", "values": [5, 7]}], results_dir=saved["dir"])
    assert [point["status"] for point in answer["points"]] == ["exists", "runnable"]
    assert answer["counts"] == {"runnable": 1, "exists": 1, "refused": 0}
    assert answer["points"][0]["record"] == "one.json"
    assert answer["points"][1]["record"] is None
    assert answer["points"][1]["record_fingerprint"] is None


def test_the_spec_key_is_not_the_fingerprint_of_the_record_that_point_already_has(saved: dict[str, Any]) -> None:
    """The key is the spec alone; the record's fingerprint also covers its data manifest."""
    point = check(saved["spec"], [], results_dir=saved["dir"])["points"][0]
    written = json.loads((saved["dir"] / "one.json").read_text(encoding="utf-8"))["fingerprint"]
    assert point["status"] == "exists" and point["record"] == "one.json"
    assert point["record_fingerprint"] == written["run"]
    assert point["spec_key"] != written["run"], "a spec key that equals a record's fingerprint is a misnamed key"
    assert point["experiment_key"] != written["experiment"]


def test_a_directory_that_does_not_exist_holds_no_records(tmp_path: Path) -> None:
    answer = check(_spec(), [], results_dir=tmp_path / "not_here")
    assert answer["points"][0]["status"] == "runnable"


def test_an_unknown_component_is_refused_with_the_message_the_pipeline_gives(tmp_path: Path) -> None:
    answer = check({**_spec(), "model": {"id": "no_such_model"}}, [], results_dir=tmp_path)
    point = answer["points"][0]
    assert point["status"] == "refused" and answer["counts"]["refused"] == 1
    assert point["reason"] == (
        "unknown estimator 'no_such_model'; registered estimator ids are: cosine, dgcnn, eegnet, gradient_boosting, "
        "lda, logistic, mahalanobis, random_forest, random_forest_regressor, ridge, svm"
    )
    assert point["spec_key"] is None and point["experiment_key"] is None
    assert point["group"] is None and point["name"] is None and point["record_fingerprint"] is None


def test_one_refused_point_does_not_stop_the_others(tmp_path: Path) -> None:
    answer = check(_spec(), [{"path": "model.n_estimators", "values": [5, -3, 7]}], results_dir=tmp_path)
    assert [point["status"] for point in answer["points"]] == ["runnable", "refused", "runnable"]
    assert "n_estimators" in str(answer["points"][1]["reason"])


def test_a_tier_3_difference_keeps_the_group_and_a_tier_1_difference_makes_a_new_one(tmp_path: Path) -> None:
    same = check(_spec(), [{"path": "seeds.model", "values": [[42], [43]]}], results_dir=tmp_path)
    assert [point["status"] for point in same["points"]] == ["runnable", "runnable"]
    assert same["points"][0]["group"] == same["points"][1]["group"]
    assert same["points"][0]["spec_key"] != same["points"][1]["spec_key"]
    assert [group["points"] for group in same["groups"]] == [[0, 1]]

    apart = check(_spec(), [{"path": "dataset.n_subjects", "values": [2, 3]}], results_dir=tmp_path)
    assert [point["status"] for point in apart["points"]] == ["runnable", "runnable"]
    assert apart["points"][0]["group"] != apart["points"][1]["group"]
    assert [group["points"] for group in apart["groups"]] == [[0], [1]]


def test_an_expansion_larger_than_the_limit_is_reported_without_expanding(tmp_path: Path) -> None:
    axes = [
        {"path": "model.n_estimators", "values": [5, 7, 9]},
        {"path": "smoother.alpha", "values": [0.05, 0.1]},
    ]
    answer = check(_spec(), axes, results_dir=tmp_path, limit=4)
    assert answer["points_total"] == 6 and answer["over_limit"] is True and answer["points"] == []
    assert "6 points" in answer["message"] and "limit is 4" in answer["message"]
    assert answer["counts"] == {"runnable": 0, "exists": 0, "refused": 0}

    within = check(_spec(), axes, results_dir=tmp_path, limit=6)
    assert within["over_limit"] is False and len(within["points"]) == 6


def test_a_record_that_a_sweep_wrote_is_found_by_a_check_of_the_same_axis(tmp_path: Path) -> None:
    """A sweep moves every swept tier 1 path to tier 2, which is part of the run key; so does a check."""
    directory = tmp_path / "records"
    directory.mkdir()
    (tmp_path / "base.yaml").write_text(json.dumps(_spec()), encoding="utf-8")
    (tmp_path / "sweep.yaml").write_text(
        json.dumps({"spec": "base.yaml", "axes": {"dataset.n_subjects": [2, 3]}}), encoding="utf-8"
    )
    swept = load_sweep(tmp_path / "sweep.yaml")
    run(swept[0].spec).save(directory / "from_sweep.json")

    answer = check(_spec(), [{"path": "dataset.n_subjects", "values": [2, 3]}], results_dir=directory)
    assert [point["spec_key"] for point in answer["points"]] == [
        swept[0].spec.fingerprint.run,
        swept[1].spec.fingerprint.run,
    ]
    assert [point["status"] for point in answer["points"]] == ["exists", "runnable"]
    assert answer["points"][0]["record"] == "from_sweep.json"
    assert answer["counts"] == {"runnable": 1, "exists": 1, "refused": 0}
    assert answer["points"][0]["group"] == resolve_spec(_spec()).fingerprint.tier1
    assert answer["points"][0]["group"] != answer["points"][1]["group"], "a tier 1 axis is still two groups"


def test_expand_gives_the_spec_the_page_sent_and_leaves_the_tier_move_to_the_sweep() -> None:
    points = expand(_spec(), [{"path": "dataset.n_subjects", "values": [2, 3]}])
    assert [point.get("comparability") for point in points] == [None, None]


def test_a_tier_a_spec_declares_itself_is_not_moved_again(tmp_path: Path) -> None:
    """The sweep leaves a path the spec already places alone, and the check agrees."""
    spec = _spec(comparability={"tiers": {"dataset.n_subjects": 1}})
    (tmp_path / "base.yaml").write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / "sweep.yaml").write_text(
        json.dumps({"spec": "base.yaml", "axes": {"dataset.n_subjects": [2, 3]}}), encoding="utf-8"
    )
    swept = load_sweep(tmp_path / "sweep.yaml")
    assert swept[0].spec.fingerprint.tiers["dataset.n_subjects"] == 1, "the sweep kept the declared tier"
    answer = check(spec, [{"path": "dataset.n_subjects", "values": [2, 3]}], results_dir=tmp_path)
    assert [point["spec_key"] for point in answer["points"]] == [
        swept[0].spec.fingerprint.run,
        swept[1].spec.fingerprint.run,
    ]
    assert answer["points"][0]["group"] != answer["points"][1]["group"]


@pytest.mark.parametrize("limit", ["many", None, 0, -1, 2.5, True, "", "12.0"])
def test_a_limit_that_is_not_a_whole_number_of_points_is_refused(tmp_path: Path, limit: Any) -> None:
    with pytest.raises(SpecError) as refusal:
        check(_spec(), [], results_dir=tmp_path, limit=limit)
    assert str(refusal.value).startswith("limit must be")
    assert repr(limit) in str(refusal.value)


def test_a_limit_written_as_text_is_read_as_a_number(tmp_path: Path) -> None:
    axis = [{"path": "model.n_estimators", "values": [5, 7]}]
    answer = check(_spec(), axis, results_dir=tmp_path, limit=" 1 ")
    assert answer["limit"] == 1 and answer["over_limit"] is True
    assert "limit is 1" in answer["message"]


def test_a_dataset_this_service_cannot_run_is_refused_by_the_gate_and_not_called_runnable(tmp_path: Path) -> None:
    """The service turns away what it knows it cannot run, rather than letting the run say so at the end.

    SEED reads its recordings from a directory, and the service passes no data
    root to a run: `execution.data_roots` is a locked path and `serve.yaml`
    refuses a `data_roots` key at startup. Before this the check called such a
    spec runnable and only the run refused it, naming two remedies (point
    `execution.data_roots` somewhere, pass `--data-root`) that nobody at the
    page can carry out.
    """
    with pytest.raises(SpecError) as refusal:
        check({**_spec(), "dataset": {"id": "seed"}}, [], results_dir=tmp_path)

    message = str(refusal.value)
    assert "dataset 'seed'" in message and "no data root" in message
    assert "synthetic" in message, "the refusal does not say which datasets this service can run"
    assert "ask an administrator" in message, "the refusal does not name a remedy a person at the page has"
    assert "execution.data_roots" not in message, "the refusal names a field the page may not send"


def test_a_dataset_on_a_sweep_axis_is_judged_like_one_in_the_spec(tmp_path: Path) -> None:
    """A sweep that puts three datasets on an axis submits all three, so every value is held to the same rule."""
    axis = [{"path": "dataset.id", "values": ["synthetic", "seed"]}]
    with pytest.raises(SpecError) as refusal:
        admit(_spec(), axis)
    assert "dataset 'seed'" in str(refusal.value)
    assert admit(_spec(), [{"path": "dataset.id", "values": ["synthetic"]}])["points_total"] == 1
