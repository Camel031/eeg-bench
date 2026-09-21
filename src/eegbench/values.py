"""Type coercion shared by component parameters and plain spec sections.

The point is consistency, not leniency. A value the spec layer accepts has one
canonical form, and that form is what gets hashed, compared, and handed to the
component. Where the declared type makes two spellings mean the same thing
(`200` and `200.0` for a tree count), they are coerced to one. Where they could
mean different things (`1` and `1.0` for sklearn's max_features), both are
kept, and the hash and the comparison engine both see the difference.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from eegbench.errors import SpecError

NoneType = type(None)

_TYPE_WORDS = {
    bool: "true or false",
    int: "an integer",
    float: "a number",
    str: "a string",
    list: "a list",
    dict: "a mapping",
    NoneType: "null",
}


def plain(value: Any) -> Any:
    """Tuples to lists, mappings to dicts, numpy scalars to Python scalars.

    Keys become strings, so two keys that differ only in type (1 and "1") would
    silently collapse into one; that is refused instead.
    """
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if name in out:
                raise SpecError(f"key {key!r} becomes '{name}', which is already a key here; write each key once")
            out[name] = plain(item)
        return out
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if type(value).__module__ == "numpy" and hasattr(value, "item"):
        return value.item()
    return value


def check_finite(label: str, value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise SpecError(f"{label} must be a finite number, got {value!r}")
    if isinstance(value, Mapping):
        for key, item in value.items():
            check_finite(f"{label}.{key}", item)
    elif isinstance(value, (list, tuple)):
        for position, item in enumerate(value):
            check_finite(f"{label}[{position}]", item)


def describe_types(types: Sequence[type]) -> str:
    return " or ".join(_TYPE_WORDS.get(t, t.__name__) for t in types)


def coerce(
    label: str,
    value: Any,
    *,
    default: Any = None,
    types: Sequence[type] | None = None,
    choices: Sequence[Any] | None = None,
) -> Any:
    """Return the canonical form of value, or refuse it with a message naming label."""
    if types is not None:
        out = _coerce_declared(label, value, tuple(types))
    else:
        out = _coerce_inferred(label, value, default)
    check_finite(label, out)
    if choices is not None and out is not None and out not in choices:
        raise SpecError(
            f"{label} must be one of {', '.join(repr(c) for c in choices)}; got {out!r}"
        )
    return out


def whole_numbers(label: str, values: list[Any] | tuple[Any, ...]) -> list[int]:
    """Integers from a list that may spell them as integral floats; anything else is refused."""
    out = []
    for value in values:
        integral_float = isinstance(value, float) and math.isfinite(value) and value.is_integer()
        if isinstance(value, bool) or not (isinstance(value, int) or integral_float):
            raise SpecError(f"{label} must list whole numbers, got {value!r}")
        out.append(int(value))
    return out


def _refuse(label: str, value: Any, expected: str) -> SpecError:
    return SpecError(f"{label} must be {expected}, got {type(value).__name__} {value!r}")


def _coerce_declared(label: str, value: Any, types: tuple[type, ...]) -> Any:
    expected = describe_types(types)
    if value is None:
        if NoneType in types:
            return None
        raise _refuse(label, value, expected)
    if isinstance(value, bool):
        if bool in types:
            return value
        raise _refuse(label, value, expected)
    if isinstance(value, int):
        if int in types:
            return value
        if float in types:
            try:
                return float(value)
            except OverflowError:
                raise _refuse(label, value, "a number small enough for a float") from None
        raise _refuse(label, value, expected)
    if isinstance(value, float):
        if float in types:
            return value
        if int in types and math.isfinite(value) and value.is_integer():
            return int(value)
        raise _refuse(label, value, expected)
    if isinstance(value, str):
        if str in types:
            return value
        raise _refuse(label, value, expected)
    if isinstance(value, (list, tuple)):
        if list in types:
            return plain(value)
        raise _refuse(label, value, expected)
    if isinstance(value, Mapping):
        if dict in types:
            return plain(value)
        raise _refuse(label, value, expected)
    raise _refuse(label, value, expected)


def _coerce_inferred(label: str, value: Any, default: Any) -> Any:
    if value is None or default is None:
        return plain(value)
    if isinstance(default, bool):
        return _coerce_declared(label, value, (bool,))
    if isinstance(default, int):
        return _coerce_declared(label, value, (int,))
    if isinstance(default, float):
        return _coerce_declared(label, value, (float,))
    if isinstance(default, str):
        return _coerce_declared(label, value, (str,))
    if isinstance(default, (list, tuple)):
        return _coerce_declared(label, value, (list,))
    if isinstance(default, Mapping):
        return _coerce_declared(label, value, (dict,))
    return plain(value)
