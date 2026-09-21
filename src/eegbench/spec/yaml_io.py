"""Reading specs from YAML without letting the parser change what was written.

Three PyYAML behaviours make a spec file say something other than what runs.
A repeated key is silently resolved to its last value. YAML 1.1 reads `5e-2`
as the string "5e-2". And keys of different YAML types (`1` and `"1"`, `true`
and `"True"`) are distinct to the parser but become one key once the spec is
normalised to strings. This loader refuses the first and the third, and fixes
the second.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from eegbench.errors import SpecError

_EXPONENT_FLOAT = re.compile(
    r"""^(?:[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+
        |[-+]?\.[0-9_]+[eE][-+]?[0-9]+)$""",
    re.X,
)


class StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate and non-string keys and reads exponent floats."""


_DECIMAL_INT = re.compile(r"^[-+]?(?:0|[1-9][0-9_]*)$")
_DECIMAL_FLOAT = re.compile(
    r"""^(?:[-+]?(?:[0-9][0-9_]*)?\.[0-9_]+
        |[-+]?[0-9][0-9_]*\.[0-9_]*
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
    re.X,
)
_REPLACED_TAGS = ("tag:yaml.org,2002:int", "tag:yaml.org,2002:float", "tag:yaml.org,2002:timestamp")

StrictLoader.yaml_implicit_resolvers = {
    key: [(tag, pattern) for tag, pattern in value if tag not in _REPLACED_TAGS]
    for key, value in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
StrictLoader.add_implicit_resolver("tag:yaml.org,2002:int", _DECIMAL_INT, list("-+0123456789"))
StrictLoader.add_implicit_resolver("tag:yaml.org,2002:float", _DECIMAL_FLOAT, list("-+0123456789."))
StrictLoader.add_implicit_resolver("tag:yaml.org,2002:float", _EXPONENT_FLOAT, list("-+0123456789."))


def _construct_mapping(loader: StrictLoader, node: yaml.MappingNode, deep: bool = False) -> dict[str, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        line = key_node.start_mark.line + 1
        if not isinstance(key, str):
            raise SpecError(
                f"key {key!r} at line {line} is not a string; write it quoted, so that keys such "
                "as 1 and \"1\" cannot silently become one key"
            )
        if key in mapping:
            raise SpecError(
                f"duplicate key '{key}' at line {line}; a spec with a repeated key reads as one "
                "thing and runs as another"
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def load_yaml(source: str | Path) -> Any:
    """Parse YAML text, or the contents of a path, with the strict loader."""
    if isinstance(source, Path):
        try:
            text = source.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise SpecError(f"{source} is not UTF-8 text: {error}") from None
        except OSError as error:
            raise SpecError(f"{source} cannot be read: {error}") from None
    else:
        text = source
    try:
        return yaml.load(text, Loader=StrictLoader)
    except yaml.YAMLError as error:
        raise SpecError(f"the spec is not valid YAML: {error}") from error
    except RecursionError:
        raise SpecError("the spec nests mappings or lists too deeply to read") from None
