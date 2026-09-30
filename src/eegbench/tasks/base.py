"""What a task owes the runner.

A task owns one fold end to end: which rows train, which rows are scored, how
the estimator is called, and what gets recorded. The runner prepares a
FoldContext holding everything a fold could need and hands it over. That is
what lets a predictor task (fit, predict) and a scorer task (enrol, score)
share the runner, the fold record and the statistics layer without either
being squeezed into the other's shape.

A task also supplies the three things the statistics layer cannot know: how
records become units, how units become a metric under subject weights, and
what chance is. It also says what each fold record scored on its own, so a
view of saved records never has to reimplement a metric.
"""
from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from eegbench.capabilities import Capabilities
from eegbench.context import FoldContext
from eegbench.epochs import EpochIndex, LabelLevel
from eegbench.record import FoldRecord
from eegbench.statistics import UnitTable


@runtime_checkable
class Task(Protocol):
    id: str
    family: str
    higher_is_better: bool

    def prepare_index(self, index: EpochIndex) -> EpochIndex: ...

    def adopt_record_context(self, derived: Mapping[str, Any]) -> None: ...

    def check_capabilities(
        self, capabilities: Capabilities, protocol: Any, estimator: Any
    ) -> list[str]: ...

    def run_fold(self, context: FoldContext) -> FoldRecord: ...

    def summarise(self, records: Sequence[FoldRecord]) -> dict[str, Any]: ...

    def coverage_fraction(self, index: EpochIndex, rows: np.ndarray) -> float: ...

    def unit_table(self, records: Sequence[FoldRecord]) -> UnitTable: ...

    def metric_under_weights(
        self, table: UnitTable, subject_weights: np.ndarray, y_true: np.ndarray | None = None
    ) -> float: ...

    def chance_level(self, table: UnitTable) -> float: ...

    def fold_values(self, records: Sequence[FoldRecord]) -> list[dict[str, Any]]: ...

    def permutation_problems(
        self, unit: str, label_level: LabelLevel | None = None, *, subject: str = "label_permutation_null",
        remedy: str | None = None,
    ) -> list[str]:
        """Why the labels cannot be permuted with unit.

        subject names what permutes them in the messages (the statistics null,
        or a control such as random_labels), and remedy, when given, replaces
        the advice a message ends with, which is written for the null.
        """
        ...


def run_label(control_seed: int | None, model_seed: int, pair_seed: int | None = None) -> str:
    """The name of a run; a pair seed, which only a task sampling verification pairs draws, is added when given."""
    label = f"model={model_seed}" if control_seed is None else f"control={control_seed},model={model_seed}"
    return label if pair_seed is None else f"{label},pair={pair_seed}"


def summary_warnings(summary: Mapping[str, Any]) -> list[str]:
    return list(summary.get("warnings", []))
