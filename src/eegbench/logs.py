"""Logging: every refusal and every failure leaves a trace, not only a print.

Library code logs through loggers under the `eegbench` namespace and never
configures handlers itself. The CLI configures a console handler and, for a
run, a log file written next to the result record.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import TextIO

ROOT = "eegbench"
FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"{ROOT}.{name}")


def configure(
    level: int = logging.INFO,
    log_file: Path | None = None,
    stream: TextIO | None = None,
) -> list[logging.Handler]:
    """Attach handlers to the eegbench root logger; returns them so they can be removed."""
    root = logging.getLogger(ROOT)
    root.setLevel(logging.DEBUG)
    handlers: list[logging.Handler] = []
    console = logging.StreamHandler(stream or sys.stderr)
    console.setLevel(level)
    console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    handlers.append(console)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(FORMAT))
        handlers.append(file_handler)
    for handler in handlers:
        root.addHandler(handler)
    return handlers


def release(handlers: list[logging.Handler]) -> None:
    root = logging.getLogger(ROOT)
    for handler in handlers:
        root.removeHandler(handler)
        handler.close()
