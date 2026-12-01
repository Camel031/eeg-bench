"""What the torch estimators share: the lazy import, the device, the seed and the training loop.

torch is an optional extra (pip install eegbench[torch]), so nothing here or in
the torch estimators imports it when eegbench is imported. A torch estimator
imports it when it is built, which happens when the spec is resolved, and a
missing installation is refused there with a message naming the extra.

A fit depends only on its inputs, its parameters and the model seed. It runs
inside a fork of torch's random number generator seeded with
torch.manual_seed(seed), so the weight initialization and dropout come from the
seed, and the batch order comes from a separate generator seeded with the same
seed and drawn in the fitting process, so the number of DataLoader workers
does not change the result; the global generator is restored afterwards.
numpy's global generator is seeded with the same seed for the fit and restored
afterwards too; nothing in the fit draws from it now, so this only makes code
added to a fit later draw from the seed as well. On the CPU the fit also
switches on torch.use_deterministic_algorithms and restores the previous
setting after.
torch uses execution.n_jobs threads (-1 leaves torch's own default, one per
physical core) during the fit and each prediction, restored afterwards, so the
service's cap on n_jobs holds for these estimators too. A result repeats bit
for bit for the same seed, thread count, machine and torch build. Another
thread count can change the last bits of a convolution, and training carries
that into the probabilities: eegnet's moved by up to about 4e-4 between 1 and 4
threads after five passes on a small synthetic fold, while dgcnn's did not
move. On cuda nothing is made deterministic (cuBLAS and cuDNN need settings
outside this process), so a cuda result repeats only approximately.

The device is execution.device, cpu or cuda. Any other name, and cuda on a
machine where torch sees no CUDA device, is refused while the run is planned,
through the estimators' execution_problems hook, before any recording is read;
the fit checks it again before any training.

Training is a fixed number of passes over the fold's training rows, with no
early stopping and no validation rows, in shuffled mini-batches of batch_size
(the last one of a pass may be smaller), with Adam and the cross-entropy loss.
The class weight comes from the task: balanced gives each class
n_rows / (n_classes * rows of that class), as sklearn computes it; a mapping
gives the weights it names; torch's weighted cross-entropy divides a batch's
loss by the summed weights of its rows. balanced_subsample reweights a random
forest's bootstrap samples, so both estimators declare class_weight_support
no_subsample and it is refused before loading, and again here. The number of
DataLoader worker processes is the fold metadata's num_workers
(execution.num_workers), 0 when the metadata carries none. Tensors are float32.

A fitted network predicts in eval mode (dropout off, batch-normalization
statistics frozen), batch_size rows at a time. decision_scores are its softmax
probabilities, columns in the order of `classes` (the classes of the training
rows), and predict is the class with the highest probability, the first one on
a tie.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import ModuleType
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from eegbench.errors import CapabilityError

TORCH_DEVICES = ("cpu", "cuda")


def require_torch(component: str) -> ModuleType:
    """torch, or a ValueError (a refusal when the spec is resolved) naming the extra that installs it."""
    try:
        import torch
    except (ImportError, OSError) as error:
        raise ValueError(
            f"{component} needs PyTorch, which cannot be imported here ({error}); install the torch extra "
            "with pip install eegbench[torch]"
        ) from None
    return torch


def check_positive_int(component: str, name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{component} {name} must be a whole number of at least 1, got {value!r}")
    return value


def check_positive(component: str, name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(f"{component} {name} must be a number greater than 0, got {value!r}")
    return float(value)


def check_non_negative(component: str, name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
        raise ValueError(f"{component} {name} must be a number of at least 0, got {value!r}")
    return float(value)


def check_dropout(component: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
        raise ValueError(f"{component} dropout must be a rate from 0 up to but not including 1, got {value!r}")
    return float(value)


def device_problem(torch: ModuleType, device: str, component: str) -> str | None:
    """Why execution.device cannot run this estimator here, or None for cpu, or cuda where torch sees a device."""
    if device not in TORCH_DEVICES:
        return f"{component} runs on execution.device cpu or cuda, and the spec names {device!r}"
    if device == "cuda" and not torch.cuda.is_available():
        return (
            f"{component} was given execution.device cuda, and torch sees no CUDA device on this machine; set "
            "execution.device: cpu"
        )
    return None


def execution_device_problems(component: str, execution: Mapping[str, Any]) -> list[str]:
    """The plan-time device check: the resolved execution section's device against this machine."""
    problem = device_problem(require_torch(component), str(execution.get("device", "cpu")), component)
    return [] if problem is None else [problem]


def torch_device(torch: ModuleType, device: str, component: str, fold_id: str) -> str:
    """execution.device, refused unless it is cpu, or cuda on a machine where torch sees a CUDA device."""
    problem = device_problem(torch, device, component)
    if problem is not None:
        raise CapabilityError(f"{problem} (fold {fold_id})")
    return device


def loss_weights(
    class_weight: Any, classes: np.ndarray, y: np.ndarray, component: str, fold_id: str
) -> np.ndarray | None:
    """The cross-entropy weight of each class in `classes`, from the task's class weight for this fold."""
    if class_weight is None:
        return None
    if isinstance(class_weight, str) and class_weight == "balanced":
        counts = np.array([np.sum(y == value) for value in classes], dtype=np.float64)
        return len(y) / (len(classes) * counts)
    if isinstance(class_weight, Mapping):
        return np.array([float(class_weight.get(int(value), 1.0)) for value in classes])
    raise CapabilityError(
        f"{component} takes class_weight balanced or a mapping; {class_weight!r} "
        + (
            "reweights a random forest's bootstrap samples and has no meaning here"
            if class_weight == "balanced_subsample" else "is not one it knows"
        )
        + f" (fold {fold_id}); use balanced"
    )


@contextmanager
def torch_state(torch: ModuleType, n_jobs: int, device: str, seed: int | None = None) -> Iterator[int]:
    """Threads, determinism and the random generators set for one fit or prediction, then put back.

    With a seed, torch's and numpy's global generators are both seeded with it.
    Yields the number of threads torch uses inside.
    """
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    numpy_state = None if seed is None else np.random.get_state()
    devices = [] if device == "cpu" else [torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        try:
            if n_jobs > 0:
                torch.set_num_threads(int(n_jobs))
            if device == "cpu":
                torch.use_deterministic_algorithms(True)
            if seed is not None:
                torch.manual_seed(int(seed))
                np.random.seed(int(seed))
            yield torch.get_num_threads()
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            if numpy_state is not None:
                np.random.set_state(numpy_state)


def train_network(
    torch: ModuleType,
    network: Any,
    x: np.ndarray,
    codes: np.ndarray,
    weights: np.ndarray | None,
    *,
    training_epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    device: str,
    num_workers: int,
    seed: int,
    penalty: Callable[[Any], Any] | None = None,
    after_step: Callable[[Any], None] | None = None,
) -> float:
    """Train in place for exactly training_epochs passes; returns the mean batch loss of the last pass."""
    dataset = torch.utils.data.TensorDataset(
        torch.as_tensor(np.asarray(x, dtype=np.float32)), torch.as_tensor(np.asarray(codes, dtype=np.int64))
    )
    # The loader's own generator only seeds its workers; drawing the batch order from it would make the order
    # depend on num_workers, because a persistent worker pool draws from it once and a fresh iterator every pass.
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=ShuffledBatches(torch, len(dataset), batch_size, seed),
        generator=torch.Generator().manual_seed(int(seed)), num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    network.to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
    weight = None if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=device)
    loss_function = torch.nn.CrossEntropyLoss(weight=weight)
    network.train()
    last = float("nan")
    for _ in range(training_epochs):
        total, batches = 0.0, 0
        for batch, target in loader:
            batch, target = batch.to(device), target.to(device)
            optimizer.zero_grad()
            loss = loss_function(network(batch), target)
            if penalty is not None:
                loss = loss + penalty(network)
            loss.backward()
            optimizer.step()
            if after_step is not None:
                after_step(network)
            total += float(loss.detach())
            batches += 1
        last = total / batches
    network.eval()
    return last


class ShuffledBatches:
    """Row indices in a new order every pass, cut into batches of batch_size, the last one possibly smaller.

    The order comes from a generator of its own seeded with the model seed and is
    drawn in the fitting process, so it is the same whatever number of workers
    loads the batches.
    """

    def __init__(self, torch: ModuleType, n_rows: int, batch_size: int, seed: int) -> None:
        self.torch = torch
        self.n_rows = n_rows
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(int(seed))

    def __iter__(self) -> Iterator[list[int]]:
        order = self.torch.randperm(self.n_rows, generator=self.generator).tolist()
        for start in range(0, self.n_rows, self.batch_size):
            yield order[start:start + self.batch_size]

    def __len__(self) -> int:
        return -(-self.n_rows // self.batch_size)


class FittedNetwork:
    """A trained network, how its inputs are prepared, and the parameters that produced it."""

    def __init__(
        self,
        torch: ModuleType,
        network: Any,
        classes: np.ndarray,
        prepare: Callable[[np.ndarray], np.ndarray],
        device: str,
        n_jobs: int,
        batch_size: int,
        params: Mapping[str, Any],
    ) -> None:
        self.torch = torch
        self.network = network
        self._classes = np.asarray(classes)
        self._prepare = prepare
        self.device = device
        self.n_jobs = n_jobs
        self.batch_size = batch_size
        self.params = dict(params)

    @property
    def classes(self) -> np.ndarray:
        return self._classes

    def prepare(self, x: np.ndarray) -> np.ndarray:
        """The input as the network sees it (standardized, when the estimator standardizes)."""
        return self._prepare(np.asarray(x, dtype=np.float64))

    def decision_scores(self, x: np.ndarray) -> np.ndarray | None:
        torch = self.torch
        rows = self.prepare(x)
        chunks = []
        with torch_state(torch, self.n_jobs, self.device), torch.no_grad():
            for start in range(0, len(rows), self.batch_size):
                batch = torch.as_tensor(rows[start:start + self.batch_size].astype(np.float32)).to(self.device)
                chunks.append(torch.softmax(self.network(batch).double(), dim=1).cpu().numpy())
        if not chunks:
            return np.empty((0, len(self._classes)))
        return np.concatenate(chunks)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._classes[np.argmax(self.decision_scores(x), axis=1)]

    def effective_params(self) -> dict[str, Any]:
        return dict(self.params)


def run_details(
    torch: ModuleType, network: Any, classes: np.ndarray, weights: np.ndarray | None, device: str, threads: int,
    num_workers: int, training_loss: float,
) -> dict[str, Any]:
    """What every torch fit records next to its own parameters."""
    return {
        "classes": [int(value) for value in classes],
        "class_weights": None if weights is None else [float(value) for value in weights],
        "n_parameters": int(sum(parameter.numel() for parameter in network.parameters())),
        "device": device,
        "deterministic": device == "cpu",
        "num_threads": int(threads),
        "num_workers": int(num_workers),
        "training_loss": float(training_loss),
        "torch": str(torch.__version__),
    }
