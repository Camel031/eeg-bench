"""Refusals: the answers the system is designed to give instead of a number.

Everything a user can cause by writing a spec, pointing at data, or asking for
an illegal comparison raises a subclass of EegBenchRefusal. The CLI prints
those as a refusal whose first line starts with "refused:", continued on
further lines when there is more than one reason. Anything else is a defect in eegbench itself and
is allowed to surface as a traceback, so a program error can never be dressed
up as a normal refusal.
"""
from __future__ import annotations


class EegBenchRefusal(Exception):
    """A refusal the system is designed to produce: an answer, not a crash."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else self.__class__.__name__


class SpecError(EegBenchRefusal, ValueError):
    """A spec that cannot be resolved into a runnable, comparable description."""


class UnknownComponentError(SpecError, KeyError):
    """A component name that is not registered.

    It is also a KeyError because it is a failed lookup, but KeyError's own
    string form quotes the message, which is not what a user should read.
    """

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "unknown component"


class CapabilityError(EegBenchRefusal, ValueError):
    """A spec whose protocol or task asks for something the dataset cannot give."""


class ShortcutBlocked(EegBenchRefusal, RuntimeError):
    """The split does not cut the shortcut the label offers."""


class MissingDataError(EegBenchRefusal, FileNotFoundError):
    """The data a spec needs is not where the spec says it is."""


class RecordError(EegBenchRefusal, ValueError):
    """A result record that cannot be read, or would overwrite another one."""
