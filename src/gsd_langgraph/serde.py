"""Checkpoint serialization: the package's own types, for a checkpointer's msgpack allowlist.

The state of the package's graphs holds its own pydantic models, dataclasses and enums
(``PhaseRef``, ``AnsweredQuestion``, ``PiRows`` and the like). LangGraph's ``JsonPlusSerializer``
restores such values only when their module and name are allowed; in its permissive default it
logs "Deserializing unregistered type" for each and announces that a future version will refuse
them, and with ``LANGGRAPH_STRICT_MSGPACK=true`` it refuses them now. Give your checkpointer the
serializer of this module, or merge :func:`allowed_msgpack_modules` into your own allowlist::

    from langgraph.checkpoint.memory import InMemorySaver
    from gsd_langgraph.serde import serializer

    checkpointer = InMemorySaver(serde=serializer())
    # AsyncPostgresSaver.from_conn_string(url, serde=serializer())
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import importlib
import inspect
import pkgutil
from collections.abc import Iterable

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel

# Modules that are not imported to look for types: tooling entry points that import nothing a graph
# checkpoints, and optional adapters whose dependencies may be absent.
_SKIP = ("gsd_langgraph.workspace.deepagents", "gsd_langgraph.planning.cli.__main__")


def _is_checkpointable(obj: object, module: str) -> bool:
    if not inspect.isclass(obj) or obj.__module__ != module:
        return False
    return issubclass(obj, BaseModel | enum.Enum) or dataclasses.is_dataclass(obj)


@functools.cache
def _package_types() -> tuple[tuple[str, str], ...]:
    import gsd_langgraph

    found: set[tuple[str, str]] = set()
    for info in pkgutil.walk_packages(gsd_langgraph.__path__, prefix="gsd_langgraph."):
        if info.name.startswith(_SKIP) or ".testing" in info.name:
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError:  # an optional extra that is not installed
            continue
        for _, obj in inspect.getmembers(module):
            if _is_checkpointable(obj, info.name):
                found.add((obj.__module__, obj.__qualname__))
    return tuple(sorted(found))


def allowed_msgpack_modules() -> list[tuple[str, str]]:
    """``(module, name)`` of every pydantic model, dataclass and enum the package defines.

    Pass it as ``allowed_msgpack_modules`` to ``JsonPlusSerializer``, or merge it with
    ``serde.with_msgpack_allowlist(...)`` into a serializer of your own.
    """
    return list(_package_types())


def serializer(extra: Iterable[tuple[str, ...] | type] = ()) -> JsonPlusSerializer:
    """A ``JsonPlusSerializer`` that restores the package's types (and ``extra``) without warnings.

    Every other type outside LangGraph's built-in safe list is refused, as in strict mode, so a
    caller whose hooks put types of its own into state passes them in ``extra``.
    """
    return JsonPlusSerializer(allowed_msgpack_modules=[*allowed_msgpack_modules(), *extra])


__all__ = ["allowed_msgpack_modules", "serializer"]
