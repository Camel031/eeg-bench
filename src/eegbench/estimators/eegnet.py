"""EEGNet-8,2 on the epoch waveforms.

Lawhern et al. 2018, "EEGNet: a compact convolutional neural network for
EEG-based brain-computer interfaces", in the configuration the paper calls
EEGNet-8,2 and as its reference Keras code builds it. An epoch of C channels and
T samples passes through:

1. a temporal convolution with F1 (8) kernels of round(kernel_sec * fs)
   samples (64 at the paper's 128 Hz), padded as Keras pads 'same', no bias,
   then batch normalization;
2. a depthwise convolution over all C channels, D (2) spatial filters per
   temporal filter, no bias, each filter's weights held to a norm of at most
   1.0, then batch normalization, ELU, average pooling by 4 along time, and
   dropout;
3. a separable convolution: a depthwise temporal convolution of
   round(sep_kernel_sec * fs) samples (16 at 128 Hz, which after the pooling
   by 4 spans 0.5 s as in the paper) followed by F2 (16) pointwise filters,
   no bias, then batch normalization, ELU, average pooling by 8, and dropout;
4. a dense layer to the classes of the training rows, each output unit's
   weights held to a norm of at most 0.25; softmax gives the probabilities.

The kernels are given in seconds and sized by the dataset's sampling rate (after
any resampling the adapter does), so the network sees the same time spans at
any rate; a kernel is round(seconds * fs) samples, halves rounded to even. The
two poolings floor, so an epoch needs at least 32 samples. The max-norm
constraints are applied after every Adam step, as Keras applies constraints.
Batch normalization uses Keras's defaults (momentum 0.99 in Keras's sense, 0.01
in torch's; epsilon 0.001). Weights are initialized with torch's defaults, not
Keras's Glorot initialization, and the paper's training choices that the
benchmark owns are not used: there is no early stopping on validation rows
(training runs a fixed number of passes) and the class weight is the task's.
With standardize true (the default) each channel is z-scored with the mean and
standard deviation of the fold's training rows, an addition the paper does not
make.

The sampling rate is read from the dataset's capabilities when the run is
planned: the fold metadata does not carry it, so the estimator keeps the rate
it was planned with and refuses to fit without one. Kernels shorter than one
sample, and epochs too short for the two poolings, are refused before loading
when the dataset declares its epoch length, and at fit otherwise. How the
estimator is seeded, which devices it runs on and how it trains are described
in torch_common.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.errors import CapabilityError
from eegbench.estimators.torch_common import (
    FittedNetwork,
    check_dropout,
    check_non_negative,
    check_positive,
    check_positive_int,
    execution_device_problems,
    loss_weights,
    require_torch,
    run_details,
    torch_device,
    torch_state,
    train_network,
)
from eegbench.record import FoldMeta
from eegbench.registry import register

FIRST_POOL = 4
SECOND_POOL = 8
DEPTHWISE_MAX_NORM = 1.0
DENSE_MAX_NORM = 0.25
MIN_SAMPLES = FIRST_POOL * SECOND_POOL

EEGNET_DEFAULTS: dict[str, Any] = {
    "F1": 8,
    "D": 2,
    "F2": 16,
    "kernel_sec": 0.5,
    "sep_kernel_sec": 0.125,
    "dropout": 0.5,
    "learning_rate": 1e-3,
    "training_epochs": 100,
    "batch_size": 64,
    "weight_decay": 0.0,
    "standardize": True,
}

EEGNET_DOCS: dict[str, str] = {
    "F1": "Number of temporal filters in the first convolution; EEGNet-8,2 uses 8. Must be at least 1.",
    "D": (
        "Depth multiplier: spatial filters the depthwise convolution learns over all channels for each "
        "temporal filter; EEGNet-8,2 uses 2. Must be at least 1."
    ),
    "F2": (
        "Number of pointwise filters in the separable convolution; EEGNet-8,2 uses 16, which is F1 * D. "
        "Must be at least 1."
    ),
    "kernel_sec": (
        "Length in seconds of the temporal convolution kernel, which has round(kernel_sec * fs) samples at "
        "the dataset's sampling rate: 64 at 128 Hz as in the paper. Must be greater than 0; a kernel shorter "
        "than one sample is refused when the run is planned."
    ),
    "sep_kernel_sec": (
        "Length in seconds of the separable convolution's temporal kernel, sized at the input rate as the "
        "paper sizes it: round(sep_kernel_sec * fs) samples, 16 at 128 Hz, applied after pooling by 4. Must "
        "be greater than 0; a kernel shorter than one sample is refused when the run is planned."
    ),
    "dropout": (
        "Dropout rate after each of the two pooling layers while training, from 0 up to but not including 1. "
        "The paper uses 0.5 across subjects and 0.25 within a subject."
    ),
    "learning_rate": "Adam learning rate. Must be greater than 0.",
    "training_epochs": (
        "Number of passes over the fold's training rows (training epochs, not EEG epochs). Every fit runs "
        "exactly this many, with no early stopping and no validation rows. Must be at least 1."
    ),
    "batch_size": (
        "Training rows per Adam step, reshuffled with the model seed on every pass; the last batch of a pass "
        "may be smaller. Also how many rows are predicted at a time. Must be at least 1."
    ),
    "weight_decay": (
        "L2 penalty Adam adds to every parameter's gradient (torch's Adam, not AdamW). 0.0 applies none; must "
        "be at least 0."
    ),
    "standardize": (
        "When true, each channel is z-scored with the mean and standard deviation (ddof 0) over the fold's "
        "training rows and samples, and the same values are applied to its test rows; a channel with no "
        "spread is only centered. When false the waveform is used as it is."
    ),
}


def kernel_length(seconds: float, fs: float) -> int:
    """A kernel of `seconds` in samples at `fs`, rounded to the nearest sample (halves to even)."""
    return int(round(seconds * fs))


def eegnet_network(
    n_channels: int, n_samples: int, n_classes: int, F1: int, D: int, F2: int, kernel_samples: int,
    sep_kernel_samples: int, dropout: float,
) -> Any:
    """The EEGNet layers as a torch Sequential taking (rows, channels, samples) and giving class logits."""
    torch = require_torch("eegnet")
    nn = torch.nn

    def same_padding(kernel: int) -> Any:
        before = (kernel - 1) // 2
        return nn.ZeroPad2d((before, kernel - 1 - before, 0, 0))

    def batch_norm(features: int) -> Any:
        return nn.BatchNorm2d(features, momentum=0.01, eps=1e-3)

    return nn.Sequential(OrderedDict([
        ("unflatten", nn.Unflatten(1, (1, n_channels))),
        ("temporal_pad", same_padding(kernel_samples)),
        ("temporal", nn.Conv2d(1, F1, (1, kernel_samples), bias=False)),
        ("temporal_norm", batch_norm(F1)),
        ("depthwise", nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)),
        ("depthwise_norm", batch_norm(F1 * D)),
        ("depthwise_elu", nn.ELU()),
        ("pool1", nn.AvgPool2d((1, FIRST_POOL))),
        ("dropout1", nn.Dropout(dropout)),
        ("separable_pad", same_padding(sep_kernel_samples)),
        ("separable_depthwise", nn.Conv2d(F1 * D, F1 * D, (1, sep_kernel_samples), groups=F1 * D, bias=False)),
        ("separable_pointwise", nn.Conv2d(F1 * D, F2, 1, bias=False)),
        ("separable_norm", batch_norm(F2)),
        ("separable_elu", nn.ELU()),
        ("pool2", nn.AvgPool2d((1, SECOND_POOL))),
        ("dropout2", nn.Dropout(dropout)),
        ("flatten", nn.Flatten()),
        ("dense", nn.Linear(F2 * (n_samples // FIRST_POOL // SECOND_POOL), n_classes)),
    ]))


def _max_norm(torch: Any, network: Any) -> None:
    """Hold each depthwise filter to norm 1.0 and each dense output unit to norm 0.25, as Keras's max_norm."""
    with torch.no_grad():
        for layer, limit in ((network.depthwise, DEPTHWISE_MAX_NORM), (network.dense, DENSE_MAX_NORM)):
            layer.weight.copy_(torch.renorm(layer.weight, p=2, dim=0, maxnorm=limit))


def _short_epoch(n_samples: int) -> str:
    return (
        f"eegnet pools the time axis by {FIRST_POOL} and then by {SECOND_POOL}, so an epoch needs at least "
        f"{MIN_SAMPLES} samples; these epochs have {n_samples}"
    )


@register("estimator", "eegnet", defaults=EEGNET_DEFAULTS, docs=EEGNET_DOCS)
class EegnetEstimator:
    """EEGNet-8,2 (Lawhern et al. 2018) on the epoch waveforms, trained with Adam for a fixed number of passes."""

    id = "eegnet"
    family = "predictor"
    input_kind = "waveform"
    provides_scores = True
    is_stochastic = True
    needs_inner_split = False
    class_weight_support = "no_subsample"

    def __init__(
        self,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_sec: float = 0.5,
        sep_kernel_sec: float = 0.125,
        dropout: float = 0.5,
        learning_rate: float = 1e-3,
        training_epochs: int = 100,
        batch_size: int = 64,
        weight_decay: float = 0.0,
        standardize: bool = True,
    ) -> None:
        require_torch(self.id)
        if not isinstance(standardize, bool):
            raise TypeError(f"eegnet standardize must be true or false, got {standardize!r}")
        self.params: dict[str, Any] = {
            "F1": check_positive_int(self.id, "F1", F1),
            "D": check_positive_int(self.id, "D", D),
            "F2": check_positive_int(self.id, "F2", F2),
            "kernel_sec": check_positive(self.id, "kernel_sec", kernel_sec),
            "sep_kernel_sec": check_positive(self.id, "sep_kernel_sec", sep_kernel_sec),
            "dropout": check_dropout(self.id, dropout),
            "learning_rate": check_positive(self.id, "learning_rate", learning_rate),
            "training_epochs": check_positive_int(self.id, "training_epochs", training_epochs),
            "batch_size": check_positive_int(self.id, "batch_size", batch_size),
            "weight_decay": check_non_negative(self.id, "weight_decay", weight_decay),
            "standardize": standardize,
        }
        self.planned_fs: float | None = None

    def kernel_samples(self) -> tuple[int, int]:
        """The temporal and separable kernel lengths in samples at the sampling rate the run was planned with."""
        if self.planned_fs is None:
            raise CapabilityError(
                "eegnet sizes its kernels in seconds and takes the sampling rate from the dataset when the run is "
                "planned; this estimator was not planned, so it has no sampling rate to fit with"
            )
        return (
            kernel_length(self.params["kernel_sec"], self.planned_fs),
            kernel_length(self.params["sep_kernel_sec"], self.planned_fs),
        )

    def problems(self, capabilities: Capabilities, width: int | None, n_classes: int | None) -> list[str]:
        """The kernels and the epoch length against the dataset's sampling rate, checked before loading."""
        self.planned_fs = float(capabilities.fs)
        problems = []
        for name, samples in zip(("kernel_sec", "sep_kernel_sec"), self.kernel_samples()):
            if samples < 1:
                problems.append(
                    f"eegnet {name}={self.params[name]} is {samples} samples at {self.planned_fs} Hz; a kernel "
                    "needs at least one sample"
                )
        if capabilities.epoch_sec is not None:
            n_samples = kernel_length(capabilities.epoch_sec, capabilities.fs)
            if n_samples < MIN_SAMPLES:
                problems.append(_short_epoch(n_samples))
        return problems

    def execution_problems(self, execution: Mapping[str, Any]) -> list[str]:
        """execution.device against this machine, checked while the run is planned (see torch_common)."""
        return execution_device_problems(self.id, execution)

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> FittedNetwork:
        torch = require_torch(self.id)
        device = torch_device(torch, meta.device, self.id, meta.fold_id)
        temporal, separable = self.kernel_samples()
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 3:
            raise CapabilityError(f"eegnet takes (epoch, channel, sample) waveforms, got shape {x.shape}")
        _, n_channels, n_samples = x.shape
        if n_samples < MIN_SAMPLES:
            raise CapabilityError(_short_epoch(n_samples))
        y = np.asarray(y)
        classes = np.unique(y)
        weights = loss_weights(meta.class_weight, classes, y, self.id, meta.fold_id)
        prepare = _standardiser(x) if self.params["standardize"] else _unchanged
        num_workers = int(getattr(meta, "num_workers", 0))
        p = self.params
        with torch_state(torch, meta.n_jobs, device, seed) as threads:
            network = eegnet_network(
                n_channels=n_channels, n_samples=n_samples, n_classes=len(classes), F1=p["F1"], D=p["D"],
                F2=p["F2"], kernel_samples=temporal, sep_kernel_samples=separable, dropout=p["dropout"],
            )
            loss = train_network(
                torch, network, prepare(x), np.searchsorted(classes, y), weights,
                training_epochs=p["training_epochs"], batch_size=p["batch_size"], learning_rate=p["learning_rate"],
                weight_decay=p["weight_decay"], device=device, num_workers=num_workers, seed=seed,
                after_step=lambda net: _max_norm(torch, net),
            )
        params = {
            "id": self.id, **p, "fs": self.planned_fs, "kernel_samples": temporal, "sep_kernel_samples": separable,
            "n_channels": int(n_channels), "n_samples": int(n_samples),
            **run_details(torch, network, classes, weights, device, threads, num_workers, loss),
        }
        return FittedNetwork(torch, network, classes, prepare, device, meta.n_jobs, p["batch_size"], params)


def _unchanged(x: np.ndarray) -> np.ndarray:
    return x


def _standardiser(x: np.ndarray) -> Any:
    """Per-channel z-scoring with the statistics of these (training) rows; a flat channel is only centered."""
    mean = x.mean(axis=(0, 2))[None, :, None]
    sd = x.std(axis=(0, 2))
    sd = np.where(sd > 0, sd, 1.0)[None, :, None]

    def standardise(rows: np.ndarray) -> np.ndarray:
        return (rows - mean) / sd

    return standardize
