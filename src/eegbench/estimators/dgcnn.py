"""DGCNN on the (channel, band) features.

Song et al. 2018, "EEG emotion recognition using dynamical graph convolutional
neural networks": the channels are the nodes of a graph whose adjacency is
learned with the rest of the network, and a Chebyshev graph convolution mixes
each channel's band features with its neighbours'. The training settings are
the ones the source pipeline's DGCNN comparison used with LibEER's model
(the source pipeline/emotion/dashboard/dgcnn_compare.py): Adam with learning rate 0.0015,
80 passes, batches of 64, cross-entropy plus an L2 penalty with weight 0.01 on
the adjacency. LibEER itself is not on this machine, so the network below is
written from the paper and these choices are made where the paper and LibEER's
configuration leave room:

- Adjacency: a learnable C x C matrix W, initialised with Xavier-uniform
  values. The graph uses A = ReLU((W + W^T) / 2), so the adjacency is
  non-negative, as the paper keeps it with a ReLU, and symmetric, which the
  spectral (Chebyshev) derivation assumes.
- Laplacian: the normalised Laplacian L = I - D^(-1/2) A D^(-1/2), with each
  degree increased by 1e-10 so a channel that loses every edge divides by no
  zero, scaled as L~ = 2 L / lambda_max - I with lambda_max taken as 2 (its
  upper bound), so L~ = -D^(-1/2) A D^(-1/2).
- Graph convolution: k Chebyshev terms T_0(L~) x = x, T_1(L~) x = L~ x,
  T_j = 2 L~ T_(j-1) - T_(j-2), each multiplied by its own learnable
  (band x hidden) matrix, summed, plus one bias per hidden unit. The default
  k 2 reaches direct neighbours.
- One graph-convolution layer of `hidden` (32) units per channel, then ReLU,
  dropout (0.5; the rate LibEER's configuration uses is not recorded here),
  and one dense layer from channels x hidden to the classes of the training
  rows. There is no batch normalisation and no second dense layer. Every
  weight other than W keeps torch's default initialisation.
- The L2 penalty is adjacency_l2 times the sum of squares of W, added to the
  cross-entropy of every batch.

The features arrive as the representation steps leave them, before assembly:
one row per epoch, (channel, band), with any contrasts already on the band
axis. The network learns no normalisation of its own, so any scaling is the
representation's (a baseline step). How the estimator is seeded, which devices
it runs on and how it trains are described in torch_common.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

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

DEGREE_EPS = 1e-10

DGCNN_DEFAULTS: dict[str, Any] = {
    "k": 2,
    "hidden": 32,
    "dropout": 0.5,
    "learning_rate": 0.0015,
    "training_epochs": 80,
    "batch_size": 64,
    "adjacency_l2": 0.01,
}

DGCNN_DOCS: dict[str, str] = {
    "k": (
        "Number of Chebyshev terms T_0 to T_(k-1) of the scaled graph Laplacian in the graph convolution; 1 "
        "mixes no neighbours and 2 reaches direct neighbours. Must be at least 1."
    ),
    "hidden": "Output features per channel of the graph convolution. Must be at least 1.",
    "dropout": "Dropout rate after the graph convolution while training, from 0 up to but not including 1.",
    "learning_rate": (
        "Adam learning rate; 0.0015 is the setting of the source pipeline's DGCNN comparison. Must be greater "
        "than 0."
    ),
    "training_epochs": (
        "Number of passes over the fold's training rows (training epochs, not EEG epochs); 80 as in the source "
        "pipeline's DGCNN comparison. Every fit runs exactly this many, with no early stopping. Must be at "
        "least 1."
    ),
    "batch_size": (
        "Training rows per Adam step, reshuffled with the model seed on every pass; the last batch of a pass "
        "may be smaller. Also how many rows are predicted at a time. Must be at least 1."
    ),
    "adjacency_l2": (
        "Weight of the penalty added to every batch's cross-entropy: this value times the sum of squares of the "
        "learnable adjacency matrix. 0.0 adds none; must be at least 0."
    ),
}


def scaled_laplacian(torch: Any, weight: Any) -> Any:
    """L~ = 2 L / 2 - I = -D^(-1/2) A D^(-1/2) for A = ReLU((W + W^T) / 2)."""
    adjacency = torch.relu((weight + weight.T) / 2)
    scale = 1.0 / torch.sqrt(adjacency.sum(dim=1) + DEGREE_EPS)
    return -(scale[:, None] * adjacency * scale[None, :])


def dgcnn_network(n_channels: int, n_bands: int, n_classes: int, k: int, hidden: int, dropout: float) -> Any:
    """The DGCNN layers as a torch module taking (rows, channels, bands) and giving class logits."""
    torch = require_torch("dgcnn")
    nn = torch.nn

    class ChebyshevGraphNetwork(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adjacency = nn.Parameter(torch.empty(n_channels, n_channels))
            nn.init.xavier_uniform_(self.adjacency)
            self.terms = nn.ModuleList(nn.Linear(n_bands, hidden, bias=order == 0) for order in range(k))
            self.dropout = nn.Dropout(dropout)
            self.dense = nn.Linear(n_channels * hidden, n_classes)

        def forward(self, x: Any) -> Any:
            laplacian = scaled_laplacian(torch, self.adjacency)
            out = self.terms[0](x)
            previous, current = x, x
            for order, term in enumerate(self.terms[1:], start=1):
                if order == 1:
                    current = torch.matmul(laplacian, x)
                else:
                    previous, current = current, 2 * torch.matmul(laplacian, current) - previous
                out = out + term(current)
            return self.dense(self.dropout(torch.relu(out)).flatten(1))

    return ChebyshevGraphNetwork()


def adjacency_penalty(network: Any, weight: float) -> Any:
    """weight times the sum of squares of the learnable adjacency."""
    return weight * (network.adjacency ** 2).sum()


@register("estimator", "dgcnn", defaults=DGCNN_DEFAULTS, docs=DGCNN_DOCS)
class DgcnnEstimator:
    """DGCNN (Song et al. 2018): a Chebyshev graph convolution over a learned channel adjacency on the features."""

    id = "dgcnn"
    family = "predictor"
    input_kind = "features"
    provides_scores = True
    is_stochastic = True
    needs_inner_split = False
    class_weight_support = "no_subsample"

    def __init__(
        self,
        k: int = 2,
        hidden: int = 32,
        dropout: float = 0.5,
        learning_rate: float = 0.0015,
        training_epochs: int = 80,
        batch_size: int = 64,
        adjacency_l2: float = 0.01,
    ) -> None:
        require_torch(self.id)
        self.params: dict[str, Any] = {
            "k": check_positive_int(self.id, "k", k),
            "hidden": check_positive_int(self.id, "hidden", hidden),
            "dropout": check_dropout(self.id, dropout),
            "learning_rate": check_positive(self.id, "learning_rate", learning_rate),
            "training_epochs": check_positive_int(self.id, "training_epochs", training_epochs),
            "batch_size": check_positive_int(self.id, "batch_size", batch_size),
            "adjacency_l2": check_non_negative(self.id, "adjacency_l2", adjacency_l2),
        }

    def execution_problems(self, execution: Mapping[str, Any]) -> list[str]:
        """execution.device against this machine, checked while the run is planned (see torch_common)."""
        return execution_device_problems(self.id, execution)

    def fit(self, x: np.ndarray, y: np.ndarray, meta: FoldMeta, seed: int) -> FittedNetwork:
        torch = require_torch(self.id)
        device = torch_device(torch, meta.device, self.id, meta.fold_id)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 3:
            raise CapabilityError(f"dgcnn takes (epoch, channel, band) features, got shape {x.shape}")
        _, n_channels, n_bands = x.shape
        y = np.asarray(y)
        classes = np.unique(y)
        weights = loss_weights(meta.class_weight, classes, y, self.id, meta.fold_id)
        num_workers = int(getattr(meta, "num_workers", 0))
        p = self.params
        penalty = None
        if p["adjacency_l2"] > 0:
            def penalty(net: Any) -> Any:
                return adjacency_penalty(net, p["adjacency_l2"])
        with torch_state(torch, meta.n_jobs, device, seed) as threads:
            network = dgcnn_network(
                n_channels=n_channels, n_bands=n_bands, n_classes=len(classes), k=p["k"], hidden=p["hidden"],
                dropout=p["dropout"],
            )
            loss = train_network(
                torch, network, x, np.searchsorted(classes, y), weights,
                training_epochs=p["training_epochs"], batch_size=p["batch_size"], learning_rate=p["learning_rate"],
                weight_decay=0.0, device=device, num_workers=num_workers, seed=seed, penalty=penalty,
            )
        params = {
            "id": self.id, **p, "n_channels": int(n_channels), "n_bands": int(n_bands),
            **run_details(torch, network, classes, weights, device, threads, num_workers, loss),
        }
        return FittedNetwork(torch, network, classes, _unchanged, device, meta.n_jobs, p["batch_size"], params)


def _unchanged(x: np.ndarray) -> np.ndarray:
    return x
