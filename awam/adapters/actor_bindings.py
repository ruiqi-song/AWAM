"""Resolve released actor attributes against a native simulator instance."""
from __future__ import annotations

from typing import Any, Mapping


def bind_actor_attributes(env: Any, attributes: Mapping[str, Any]) -> dict[str, Any]:
    """Keep released instance IDs while resolving native attributes/list entries."""
    result = {}
    for identifier, binding in attributes.items():
        if isinstance(binding, dict):
            value = getattr(env, binding["attribute"])
            if binding.get("list_index") is not None:
                value = value[binding["list_index"]]
        else:
            value = getattr(env, binding)
        result[identifier] = value
    return result
