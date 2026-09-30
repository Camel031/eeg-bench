"""The torch estimators: eegnet on the epoch waveforms and dgcnn on the (channel, band) features.

Each must build the network its documentation describes (EEGNet-8,2 with its
max-norm constraints; a Chebyshev graph convolution over a learnable
adjacency, checked here against a straightforward numpy computation), train it
for a fixed number of passes with the task's class weight as the weight of its
cross-entropy loss, give the same probabilities for the same seed on the CPU
without leaving torch's or numpy's global state changed, refuse what it cannot
run (a device that is not there, before loading and again at fit, epochs too
short for the network, a random-forest-only class weight, a missing torch
installation), and run end to end on the synthetic adapter. The
execution.num_workers field, which a run hands to the data loader, and the
torch version in the environment are checked here too. The tests here seed
and draw from both global generators, and leave them as they found them for
the tests that run after this module.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest
from sklearn.utils.class_weight import compute_class_weight

from conftest import synthetic_spec
from eegbench.capabilities import Capabilities
from eegbench.datasets.synthetic import SyntheticAdapter
from eegbench.environment import optional_version, versions
from eegbench.epochs import LabelLevel
from eegbench.errors import CapabilityError, SpecError
from eegbench.estimators.torch_common import torch_state
from eegbench.record import FoldMeta
from eegbench.registry import REGISTRY
from eegbench.runner import plan, run
from eegbench.serve.catalog import LOCKED_PATHS, catalog
from eegbench.spec import resolve_spec

TORCH_ESTIMATORS = ("eegnet", "dgcnn")


@pytest.fixture()
def torch() -> Iterator[ModuleType]:
    """torch, with its and numpy's global generators put back after the test, since tests here seed or draw from them."""
    module = pytest.importorskip("torch")
    numpy_state = np.random.get_state()
    try:
        with module.random.fork_rng(devices=[]):
            yield module
    finally:
        np.random.set_state(numpy_state)


@pytest.fixture(scope="module", autouse=True)
def global_generators_left_as_found() -> Iterator[None]:
    """Fail this module when its tests leave numpy's or torch's global generator changed for the tests after it."""
    torch_module = importlib.import_module("torch") if importlib.util.find_spec("torch") is not None else None
    numpy_before = np.random.get_state()
    torch_before = torch_module.random.get_rng_state() if torch_module is not None else None
    yield
    numpy_after = np.random.get_state()
    same_numpy = numpy_after[0] == numpy_before[0] and np.array_equal(numpy_after[1], numpy_before[1])
    same_numpy = same_numpy and tuple(numpy_after[2:]) == tuple(numpy_before[2:])
    assert same_numpy, "a test here left numpy's global generator changed"
    if torch_module is not None:
        after = torch_module.random.get_rng_state()
        assert torch_module.equal(after, torch_before), "a test here left torch's global generator changed"


@pytest.fixture()
def no_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every way of reading a synthetic recording fail the test."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("a recording was read before the spec was refused")

    monkeypatch.setattr(SyntheticAdapter, "iter_recordings", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "load", must_not_load)
    monkeypatch.setattr(SyntheticAdapter, "_recording", must_not_load)


def _meta(n_rows: int, class_weight: Any = None, device: str = "cpu") -> FoldMeta:
    return FoldMeta(
        fold_id="f", train_rows=np.arange(n_rows), test_rows=np.arange(0), class_weight=class_weight, n_jobs=1,
        device=device,
    )


def _capabilities(fs: float = 128.0, epoch_sec: float | None = 1.0, n_channels: int = 3) -> Capabilities:
    return Capabilities(
        dataset_id="test", n_subjects=1, sessions_per_subject={1: 1}, session_ids=(1,),
        label_level=LabelLevel.TRIAL, cross_day=False, ch_names=tuple(f"CH{i}" for i in range(n_channels)),
        fs=fs, label_names=("a", "b"), hop_sec=epoch_sec, epoch_sec=epoch_sec,
    )


def _waveforms(n_rows: int = 24, n_channels: int = 3, n_samples: int = 128, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.arange(n_rows) % 2
    time = np.arange(n_samples) / 128.0
    wave = np.sin(2 * np.pi * 10.0 * time)
    x = rng.normal(size=(n_rows, n_channels, n_samples)) + 2.0 * y[:, None, None] * wave
    return x, y


def _features(n_rows: int = 30, n_channels: int = 4, n_bands: int = 5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.arange(n_rows) % 3
    x = rng.normal(size=(n_rows, n_channels, n_bands)) + 0.7 * y[:, None, None]
    return x, y


def _planned_eegnet(params: dict[str, Any] | None = None, fs: float = 128.0) -> Any:
    estimator = REGISTRY.build("estimator", "eegnet", params)
    assert estimator.problems(_capabilities(fs=fs), None, 2) == []
    return estimator


def _model_spec(model: dict[str, Any], **sections: Any) -> dict[str, Any]:
    small = {"n_subjects": 2, "n_trials": 4, "epochs_per_trial": 4}
    chosen = {"protocol": {"id": "within_subject_cross_session"}, "task": {"id": "classification"}, **sections}
    if model["id"] == "eegnet":
        # eegnet reads the waveform, and the plan refuses a representation chain it would never see.
        chosen = {"smoother": {"id": "none"}, "baseline": {"id": "none"}, "assembly": {"id": "flatten"}, **chosen}
    return synthetic_spec(dataset=small, model=model, seeds={"model": [3]}, **chosen)


# Registration


def test_eegnet_reads_waveforms_and_dgcnn_reads_unflattened_features(torch: ModuleType) -> None:
    assert REGISTRY.build("estimator", "eegnet", {}).input_kind == "waveform"
    assert REGISTRY.build("estimator", "dgcnn", {}).input_kind == "features"


@pytest.mark.parametrize("estimator_id", TORCH_ESTIMATORS)
def test_each_torch_estimator_is_a_seeded_predictor_with_probabilities_and_no_inner_split(
    torch: ModuleType, estimator_id: str
) -> None:
    estimator = REGISTRY.build("estimator", estimator_id, {})
    assert estimator.id == estimator_id and estimator.family == "predictor"
    assert estimator.is_stochastic is True and estimator.provides_scores is True
    assert estimator.needs_inner_split is False
    assert estimator.class_weight_support == "no_subsample"


def test_the_resolved_defaults_are_the_documented_ones() -> None:
    assert REGISTRY.resolve_params("estimator", "eegnet", {}) == {
        "F1": 8, "D": 2, "F2": 16, "kernel_sec": 0.5, "sep_kernel_sec": 0.125, "dropout": 0.5,
        "learning_rate": 1e-3, "training_epochs": 100, "batch_size": 64, "weight_decay": 0.0, "standardize": True,
    }
    assert REGISTRY.resolve_params("estimator", "dgcnn", {}) == {
        "k": 2, "hidden": 32, "dropout": 0.5, "learning_rate": 0.0015, "training_epochs": 80, "batch_size": 64,
        "adjacency_l2": 0.01,
    }


@pytest.mark.parametrize("estimator_id", TORCH_ESTIMATORS)
def test_building_a_torch_estimator_without_torch_names_the_extra(
    monkeypatch: pytest.MonkeyPatch, estimator_id: str
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(SpecError, match=r"torch extra"):
        resolve_spec(_model_spec({"id": estimator_id}))


@pytest.mark.parametrize(
    ("estimator_id", "params", "fragment"),
    [
        pytest.param("eegnet", {"F1": 0}, "F1", id="eegnet-F1"),
        pytest.param("eegnet", {"kernel_sec": 0.0}, "kernel_sec", id="eegnet-kernel"),
        pytest.param("eegnet", {"dropout": 1.0}, "dropout", id="eegnet-dropout"),
        pytest.param("eegnet", {"training_epochs": 0}, "training_epochs", id="eegnet-epochs"),
        pytest.param("eegnet", {"weight_decay": -1.0}, "weight_decay", id="eegnet-decay"),
        pytest.param("dgcnn", {"k": 0}, "k", id="dgcnn-k"),
        pytest.param("dgcnn", {"batch_size": 0}, "batch_size", id="dgcnn-batch"),
        pytest.param("dgcnn", {"learning_rate": 0.0}, "learning_rate", id="dgcnn-rate"),
        pytest.param("dgcnn", {"adjacency_l2": -0.1}, "adjacency_l2", id="dgcnn-penalty"),
    ],
)
def test_an_out_of_range_parameter_is_refused_at_resolve(
    torch: ModuleType, estimator_id: str, params: dict[str, Any], fragment: str
) -> None:
    with pytest.raises(SpecError, match=fragment):
        resolve_spec(_model_spec({"id": estimator_id, **params}))


# eegnet


def test_eegnet_builds_eegnet_8_2_with_kernels_scaled_from_seconds(torch: ModuleType) -> None:
    from eegbench.estimators.eegnet import eegnet_network

    estimator = _planned_eegnet(fs=128.0)
    assert estimator.kernel_samples() == (64, 16)
    network = eegnet_network(n_channels=3, n_samples=128, n_classes=2, F1=8, D=2, F2=16, kernel_samples=64,
                             sep_kernel_samples=16, dropout=0.5)
    layers = dict(network.named_children())
    assert tuple(layers["temporal"].weight.shape) == (8, 1, 1, 64)
    assert tuple(layers["depthwise"].weight.shape) == (16, 1, 3, 1)
    assert layers["depthwise"].groups == 8
    assert tuple(layers["separable_depthwise"].weight.shape) == (16, 1, 1, 16)
    assert tuple(layers["separable_pointwise"].weight.shape) == (16, 16, 1, 1)
    assert layers["pool1"].kernel_size == (1, 4) and layers["pool2"].kernel_size == (1, 8)
    assert layers["dense"].in_features == 16 * (128 // 4 // 8) and layers["dense"].out_features == 2
    assert layers["dropout1"].p == 0.5 and layers["dropout2"].p == 0.5
    assert all(getattr(layers[name], "bias", None) is None for name in
               ("temporal", "depthwise", "separable_depthwise", "separable_pointwise"))
    assert tuple(network(torch.zeros(5, 3, 128)).shape) == (5, 2)
    assert _planned_eegnet(fs=200.0).kernel_samples() == (100, 25)


def test_eegnet_pads_its_temporal_kernels_as_keras_pads_same(torch: ModuleType) -> None:
    """An even kernel of k samples gets (k - 1) // 2 zeros before and one more after, as TensorFlow pads."""
    from eegbench.estimators.eegnet import eegnet_network

    network = eegnet_network(n_channels=2, n_samples=96, n_classes=2, F1=3, D=1, F2=3, kernel_samples=64,
                             sep_kernel_samples=16, dropout=0.0).double()
    layers = dict(network.named_children())
    assert layers["temporal_pad"].padding == (31, 32, 0, 0)
    assert layers["separable_pad"].padding == (7, 8, 0, 0)
    odd = eegnet_network(n_channels=2, n_samples=96, n_classes=2, F1=3, D=1, F2=3, kernel_samples=25,
                         sep_kernel_samples=5, dropout=0.0)
    assert dict(odd.named_children())["temporal_pad"].padding == (12, 12, 0, 0)

    x = np.random.default_rng(3).normal(size=(2, 2, 96))
    with torch.no_grad():
        got = layers["temporal"](layers["temporal_pad"](layers["unflatten"](torch.as_tensor(x)))).numpy()
    kernels = layers["temporal"].weight.detach().double().numpy()[:, 0, 0, :]
    padded = np.concatenate([np.zeros((2, 2, 31)), x, np.zeros((2, 2, 32))], axis=2)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 64, axis=2)
    expected = np.einsum("nctk,fk->nfct", windows, kernels)
    assert got.shape == expected.shape == (2, 3, 2, 96)
    assert np.allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_eegnet_keeps_the_max_norm_constraints_of_the_paper_after_every_step(torch: ModuleType) -> None:
    x, y = _waveforms()
    estimator = _planned_eegnet({"training_epochs": 3, "learning_rate": 0.05, "batch_size": 8})
    fitted = estimator.fit(x, y, _meta(len(x)), seed=0)
    layers = dict(fitted.network.named_children())
    depthwise = layers["depthwise"].weight.detach().reshape(16, -1).norm(dim=1)
    dense = layers["dense"].weight.detach().norm(dim=1)
    assert float(depthwise.max()) <= 1.0 + 1e-5
    assert float(dense.max()) <= 0.25 + 1e-5
    assert float(dense.max()) > 0.2, "the dense rows start above 0.25 and should be held at the constraint"


def test_eegnet_standardises_each_channel_with_the_training_rows_statistics_only(torch: ModuleType) -> None:
    x, y = _waveforms()
    x = x * np.array([1.0, 10.0, 0.1])[None, :, None] + np.array([5.0, -3.0, 0.0])[None, :, None]
    estimator = _planned_eegnet({"training_epochs": 1})
    fitted = estimator.fit(x, y, _meta(len(x)), seed=0)
    mean = x.mean(axis=(0, 2))
    sd = x.std(axis=(0, 2))
    probe = np.random.default_rng(5).normal(size=(4, 3, 128))
    assert np.allclose(fitted.prepare(probe), (probe - mean[None, :, None]) / sd[None, :, None])
    constant = x.copy()
    constant[:, 2, :] = 7.0
    fitted = estimator.fit(constant, y, _meta(len(x)), seed=0)
    assert np.allclose(fitted.prepare(constant)[:, 2, :], 0.0)
    raw = _planned_eegnet({"training_epochs": 1, "standardize": False}).fit(x, y, _meta(len(x)), seed=0)
    assert np.array_equal(raw.prepare(probe), probe)


def test_eegnet_refuses_to_fit_without_the_sampling_rate_the_plan_gives_it(torch: ModuleType) -> None:
    x, y = _waveforms()
    estimator = REGISTRY.build("estimator", "eegnet", {"training_epochs": 1})
    with pytest.raises(CapabilityError, match="sampling rate"):
        estimator.fit(x, y, _meta(len(x)), seed=0)


@pytest.mark.parametrize(
    ("model", "dataset", "fragment"),
    [
        pytest.param({"id": "eegnet"}, {"epoch_sec": 0.1}, "at least 32 samples", id="epoch-too-short"),
        pytest.param({"id": "eegnet", "kernel_sec": 0.001}, {}, "kernel_sec", id="temporal-kernel-empty"),
        pytest.param({"id": "eegnet", "sep_kernel_sec": 0.001}, {}, "sep_kernel_sec", id="separable-kernel-empty"),
    ],
)
def test_eegnet_refuses_epochs_its_network_cannot_take_before_loading(
    torch: ModuleType, model: dict[str, Any], dataset: dict[str, Any], fragment: str, no_loading: None
) -> None:
    spec = _model_spec(model)
    spec["dataset"].update(dataset)
    resolved = resolve_spec(spec)
    with pytest.raises(CapabilityError, match=fragment):
        plan(resolved)


def test_eegnet_checks_the_epoch_length_at_fit_when_the_dataset_does_not_declare_it(torch: ModuleType) -> None:
    estimator = REGISTRY.build("estimator", "eegnet", {"training_epochs": 1})
    assert estimator.problems(_capabilities(epoch_sec=None), None, 2) == []
    x, y = _waveforms(n_samples=20)
    with pytest.raises(CapabilityError, match="at least 32 samples"):
        estimator.fit(x, y, _meta(len(x)), seed=0)


# dgcnn


def _numpy_dgcnn(network: Any, x: np.ndarray, k: int) -> np.ndarray:
    weight = network.adjacency.detach().double().numpy()
    adjacency = np.maximum((weight + weight.T) / 2, 0.0)
    scale = 1.0 / np.sqrt(adjacency.sum(axis=1) + 1e-10)
    scaled = -(scale[:, None] * adjacency * scale[None, :])
    terms = [x, np.einsum("ij,njb->nib", scaled, x)]
    while len(terms) < k:
        terms.append(2 * np.einsum("ij,njb->nib", scaled, terms[-1]) - terms[-2])
    hidden = network.terms[0].bias.detach().double().numpy().copy()
    out = np.zeros(x.shape[:2] + (len(hidden),)) + hidden
    for term, layer in zip(terms[:k], network.terms):
        out = out + term @ layer.weight.detach().double().numpy().T
    out = np.maximum(out, 0.0).reshape(len(x), -1)
    dense = network.dense
    return out @ dense.weight.detach().double().numpy().T + dense.bias.detach().double().numpy()


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_dgcnn_is_a_chebyshev_graph_convolution_over_its_learned_adjacency(torch: ModuleType, k: int) -> None:
    from eegbench.estimators.dgcnn import dgcnn_network

    torch.manual_seed(1)
    network = dgcnn_network(n_channels=4, n_bands=5, n_classes=3, k=k, hidden=6, dropout=0.5).double().eval()
    assert tuple(network.adjacency.shape) == (4, 4) and len(network.terms) == k
    x = np.random.default_rng(2).normal(size=(7, 4, 5))
    with torch.no_grad():
        got = network(torch.as_tensor(x)).numpy()
    assert np.allclose(got, _numpy_dgcnn(network, x, k), rtol=1e-10, atol=1e-10)


def test_dgcnn_adds_an_l2_penalty_on_the_adjacency_to_the_loss(torch: ModuleType) -> None:
    from eegbench.estimators.dgcnn import adjacency_penalty, dgcnn_network

    torch.manual_seed(0)
    network = dgcnn_network(n_channels=4, n_bands=5, n_classes=3, k=2, hidden=6, dropout=0.5)
    expected = 0.01 * float((network.adjacency.detach().double() ** 2).sum())
    assert float(adjacency_penalty(network, 0.01).detach()) == pytest.approx(expected, rel=1e-6)
    assert float(adjacency_penalty(network, 0.0).detach()) == 0.0


def test_dgcnn_learns_its_adjacency_during_training(torch: ModuleType) -> None:
    x, y = _features()
    estimator = REGISTRY.build("estimator", "dgcnn", {"training_epochs": 2})
    torch.manual_seed(0)
    fitted = estimator.fit(x, y, _meta(len(x)), seed=0)
    from eegbench.estimators.dgcnn import dgcnn_network

    torch.manual_seed(0)
    untrained = dgcnn_network(n_channels=4, n_bands=5, n_classes=3, k=2, hidden=32, dropout=0.5)
    assert not torch.equal(fitted.network.adjacency.detach(), untrained.adjacency.detach())
    assert fitted.decision_scores(x).shape == (len(x), 3)


# Shared training behaviour


def test_the_task_class_weight_becomes_the_loss_weight_per_class(torch: ModuleType) -> None:
    from eegbench.estimators.torch_common import loss_weights

    classes = np.array([0, 1, 2])
    y = np.array([0, 0, 0, 0, 1, 1, 2, 0, 1])
    assert loss_weights(None, classes, y, "eegnet", "f") is None
    assert np.allclose(loss_weights("balanced", classes, y, "eegnet", "f"),
                       compute_class_weight("balanced", classes=classes, y=y))
    assert np.allclose(loss_weights({0: 1.0, 1: 2.0, 2: 3.5}, classes, y, "eegnet", "f"), [1.0, 2.0, 3.5])
    with pytest.raises(CapabilityError, match="balanced_subsample"):
        loss_weights("balanced_subsample", classes, y, "eegnet", "f")


@pytest.mark.parametrize("estimator_id", TORCH_ESTIMATORS)
@pytest.mark.parametrize("class_weight", [None, "balanced", {0: 1.0, 1: 4.0, 2: 0.5}], ids=["none", "balanced", "map"])
def test_the_class_weights_are_the_weights_of_the_cross_entropy_loss_the_network_trains_with(
    torch: ModuleType, monkeypatch: pytest.MonkeyPatch, estimator_id: str, class_weight: Any
) -> None:
    losses: list[Any] = []
    real = torch.nn.CrossEntropyLoss

    class Recorded(real):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            losses.append(self)

    monkeypatch.setattr(torch.nn, "CrossEntropyLoss", Recorded)
    small = {"training_epochs": 1, "batch_size": 8}
    if estimator_id == "eegnet":
        estimator, (x, _) = _planned_eegnet(small), _waveforms(n_rows=27)
    else:
        estimator, (x, _) = REGISTRY.build("estimator", "dgcnn", small), _features(n_rows=27)
    y = np.array([0] * 15 + [1] * 8 + [2] * 4)
    fitted = estimator.fit(x, y, _meta(len(x), class_weight), seed=0)
    (loss,) = losses
    if class_weight is None:
        assert loss.weight is None
        assert fitted.effective_params()["class_weights"] is None
        return
    expected = (compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y) if class_weight == "balanced"
                else np.array([1.0, 4.0, 0.5]))
    assert np.allclose(loss.weight.double().numpy(), expected, rtol=1e-6)
    assert np.allclose(fitted.effective_params()["class_weights"], expected)


@pytest.mark.parametrize("estimator_id", TORCH_ESTIMATORS)
def test_the_random_forest_only_weighting_is_refused_at_fit(torch: ModuleType, estimator_id: str) -> None:
    estimator = _planned_eegnet() if estimator_id == "eegnet" else REGISTRY.build("estimator", "dgcnn", {})
    x, y = _waveforms() if estimator_id == "eegnet" else _features()
    with pytest.raises(CapabilityError, match="balanced_subsample"):
        estimator.fit(x, y, _meta(len(x), "balanced_subsample"), seed=0)


@pytest.mark.parametrize("estimator_id", TORCH_ESTIMATORS)
def test_the_random_forest_only_weighting_is_refused_before_loading(
    torch: ModuleType, estimator_id: str, no_loading: None
) -> None:
    spec = resolve_spec(_model_spec({"id": estimator_id},
                                    task={"id": "classification", "class_weight": "balanced_subsample"}))
    with pytest.raises(CapabilityError, match=f"{estimator_id} takes class_weight"):
        plan(spec)


def _fit_twice(estimator_id: str, seed_a: int, seed_b: int) -> tuple[np.ndarray, np.ndarray]:
    if estimator_id == "eegnet":
        estimator = _planned_eegnet({"training_epochs": 2, "batch_size": 8})
        x, y = _waveforms()
    else:
        estimator = REGISTRY.build("estimator", "dgcnn", {"training_epochs": 2, "batch_size": 8})
        x, y = _features()
    first = estimator.fit(x, y, _meta(len(x)), seed=seed_a).decision_scores(x)
    second = estimator.fit(x, y, _meta(len(x)), seed=seed_b).decision_scores(x)
    return first, second


@pytest.mark.parametrize("estimator_id", TORCH_ESTIMATORS)
def test_the_same_seed_gives_the_same_probabilities_on_the_cpu(torch: ModuleType, estimator_id: str) -> None:
    first, second = _fit_twice(estimator_id, 7, 7)
    assert np.array_equal(first, second)
    assert np.allclose(first.sum(axis=1), 1.0, atol=1e-6)
    other, _ = _fit_twice(estimator_id, 8, 8)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("estimator_id", TORCH_ESTIMATORS)
def test_fitting_leaves_torch_global_state_as_it_found_it(torch: ModuleType, estimator_id: str) -> None:
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.manual_seed(123)
    rng_state = torch.random.get_rng_state()
    np.random.seed(456)
    _fit_twice(estimator_id, 1, 2)
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert np.array_equal(np.random.random_sample(3), np.random.RandomState(456).random_sample(3))


def test_a_seeded_fit_seeds_torch_and_numpy_with_the_model_seed_and_puts_both_back(torch: ModuleType) -> None:
    torch.manual_seed(123)
    np.random.seed(456)
    with torch_state(torch, 1, "cpu", seed=11):
        torch_draw = torch.rand(3)
        numpy_draw = np.random.random_sample(3)
    assert torch.equal(torch_draw, torch.rand(3, generator=torch.Generator().manual_seed(11)))
    assert np.array_equal(numpy_draw, np.random.RandomState(11).random_sample(3))
    assert torch.equal(torch.rand(3), torch.rand(3, generator=torch.Generator().manual_seed(123)))
    assert np.array_equal(np.random.random_sample(3), np.random.RandomState(456).random_sample(3))


def test_the_fit_uses_n_jobs_threads_and_records_what_it_used(torch: ModuleType) -> None:
    x, y = _features()
    estimator = REGISTRY.build("estimator", "dgcnn", {"training_epochs": 1})
    fitted = estimator.fit(x, y, _meta(len(x)), seed=0)
    params = fitted.effective_params()
    assert params["num_threads"] == 1 and params["device"] == "cpu" and params["num_workers"] == 0
    assert params["id"] == "dgcnn" and params["classes"] == [0, 1, 2]
    assert params["training_epochs"] == 1 and params["n_parameters"] > 0


def test_predictions_are_the_class_with_the_highest_probability(torch: ModuleType) -> None:
    x, y = _features()
    fitted = REGISTRY.build("estimator", "dgcnn", {"training_epochs": 2}).fit(x, y + 1, _meta(len(x)), seed=0)
    scores = fitted.decision_scores(x)
    assert list(fitted.classes) == [1, 2, 3]
    assert np.array_equal(fitted.predict(x), np.array([1, 2, 3])[np.argmax(scores, axis=1)])


@pytest.mark.parametrize("estimator_id", TORCH_ESTIMATORS)
def test_a_device_that_is_not_there_is_refused_before_training(
    torch: ModuleType, monkeypatch: pytest.MonkeyPatch, estimator_id: str
) -> None:
    estimator = _planned_eegnet() if estimator_id == "eegnet" else REGISTRY.build("estimator", "dgcnn", {})
    x, y = _waveforms() if estimator_id == "eegnet" else _features()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(CapabilityError, match="cuda"):
        estimator.fit(x, y, _meta(len(x), device="cuda"), seed=0)
    with pytest.raises(CapabilityError, match="cpu or cuda"):
        estimator.fit(x, y, _meta(len(x), device="tpu"), seed=0)


@pytest.mark.parametrize("estimator_id", TORCH_ESTIMATORS)
@pytest.mark.parametrize(
    ("device", "fragment"),
    [pytest.param("cuda", "torch sees no CUDA device", id="cuda-absent"),
     pytest.param("tpu", "cpu or cuda, and the spec names 'tpu'", id="unknown-name")],
)
def test_a_device_that_is_not_there_is_refused_before_loading(
    torch: ModuleType, monkeypatch: pytest.MonkeyPatch, estimator_id: str, device: str, fragment: str,
    no_loading: None,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    spec = resolve_spec(_model_spec({"id": estimator_id}, execution={"n_jobs": 1, "device": device}))
    with pytest.raises(CapabilityError, match=fragment):
        plan(spec)


@pytest.mark.parametrize("estimator_id", TORCH_ESTIMATORS)
def test_cpu_and_an_available_cuda_device_pass_the_plan(
    torch: ModuleType, monkeypatch: pytest.MonkeyPatch, estimator_id: str
) -> None:
    estimator = REGISTRY.build("estimator", estimator_id, {})
    assert estimator.execution_problems({"device": "cpu", "n_jobs": 1, "num_workers": 0}) == []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert estimator.execution_problems({"device": "cuda", "n_jobs": 1, "num_workers": 0}) == []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert len(estimator.execution_problems({"device": "cuda", "n_jobs": 1, "num_workers": 0})) == 1


def test_the_data_loader_gets_the_fold_metadata_num_workers(torch: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    real = torch.utils.data.DataLoader

    def recording(*args: Any, **kwargs: Any) -> Any:
        seen.append(dict(kwargs))
        return real(*args, **{**kwargs, "num_workers": 0, "persistent_workers": False})

    monkeypatch.setattr(torch.utils.data, "DataLoader", recording)
    x, y = _features()
    estimator = REGISTRY.build("estimator", "dgcnn", {"training_epochs": 1, "batch_size": 8})
    meta = SimpleNamespace(**{**_meta(len(x)).__dict__, "num_workers": 3})
    fitted = estimator.fit(x, y, meta, seed=0)
    assert seen[0]["num_workers"] == 3 and seen[0]["persistent_workers"] is True
    assert fitted.effective_params()["num_workers"] == 3


def test_every_pass_draws_a_new_order_of_all_rows_in_batches_from_the_seed(torch: ModuleType) -> None:
    from eegbench.estimators.torch_common import ShuffledBatches

    batches = ShuffledBatches(torch, 10, 4, seed=5)
    first, second = list(batches), list(batches)
    assert [len(batch) for batch in first] == [4, 4, 2] and len(batches) == 3
    assert sorted(sum(first, [])) == list(range(10)) and sorted(sum(second, [])) == list(range(10))
    assert first != second
    assert list(ShuffledBatches(torch, 10, 4, seed=5)) == first


def test_worker_processes_do_not_change_the_fitted_probabilities(torch: ModuleType) -> None:
    x, y = _features(n_rows=24)
    estimator = REGISTRY.build("estimator", "dgcnn", {"training_epochs": 3, "batch_size": 8})
    alone = estimator.fit(x, y, _meta(len(x)), seed=4).decision_scores(x)
    meta = SimpleNamespace(**{**_meta(len(x)).__dict__, "num_workers": 1})
    helped = estimator.fit(x, y, meta, seed=4).decision_scores(x)
    assert np.array_equal(alone, helped)


def test_a_run_hands_execution_num_workers_to_the_data_loader(
    torch: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []
    real = torch.utils.data.DataLoader

    def recording(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["num_workers"])
        return real(*args, **{**kwargs, "num_workers": 0, "persistent_workers": False})

    monkeypatch.setattr(torch.utils.data, "DataLoader", recording)
    spec = _model_spec({"id": "dgcnn", "training_epochs": 1, "batch_size": 16},
                       execution={"n_jobs": 1, "num_workers": 2})
    run(resolve_spec(spec))
    assert seen and set(seen) == {2}


# End to end


def test_eegnet_runs_end_to_end_on_the_synthetic_waveforms(torch: ModuleType) -> None:
    record = run(resolve_spec(_model_spec({"id": "eegnet", "training_epochs": 1, "batch_size": 16})))
    assert record.summary["value"] is not None
    assert all(fold.effective_params["id"] == "eegnet" for fold in record.folds)
    assert record.folds[0].effective_params["kernel_samples"] == 100
    assert record.folds[0].rows["score"].shape[1] == 3


def test_dgcnn_runs_end_to_end_on_the_synthetic_features(torch: ModuleType) -> None:
    record = run(resolve_spec(_model_spec({"id": "dgcnn", "training_epochs": 2, "batch_size": 16})))
    assert record.summary["value"] is not None
    assert all(fold.effective_params["id"] == "dgcnn" for fold in record.folds)
    assert record.folds[0].effective_params["n_channels"] == 4
    assert record.folds[0].effective_params["n_bands"] == 5


# execution.num_workers, the environment and the service


def test_num_workers_defaults_to_zero_is_tier_3_and_refuses_a_negative_count() -> None:
    zero = resolve_spec(synthetic_spec())
    two = resolve_spec(synthetic_spec(execution={"n_jobs": 1, "num_workers": 2}))
    assert zero.section("execution")["num_workers"] == 0
    assert "execution.num_workers" in two.fingerprint.tier_fields(3)
    assert zero.fingerprint.experiment == two.fingerprint.experiment
    with pytest.raises(SpecError, match="num_workers"):
        resolve_spec(synthetic_spec(execution={"n_jobs": 1, "num_workers": -1}))


def test_the_service_keeps_num_workers_at_its_default() -> None:
    assert "execution.num_workers" in LOCKED_PATHS
    fields = {field["path"]: field for section in catalog()["sections"] for field in section.get("fields", [])}
    assert fields["execution.num_workers"]["locked"] is True


def test_the_environment_records_the_installed_torch_version_or_null() -> None:
    """Installed means found with package metadata, read without importing torch.

    An installation that is found but does not import is still recorded; a
    spec naming a torch estimator is refused at resolve there, so only a run
    that does not use torch can carry that version.
    """
    assert "torch" in versions()
    assert optional_version("no_such_module_eegbench", "no-such-distribution") is None
    if importlib.util.find_spec("torch") is None:
        assert versions()["torch"] is None
        return
    try:
        import torch
    except (ImportError, OSError):
        assert versions()["torch"] == importlib.metadata.version("torch")
    else:
        assert versions()["torch"] == torch.__version__
