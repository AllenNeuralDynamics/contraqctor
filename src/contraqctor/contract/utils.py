"""``describe_contract``: a JSON-safe description of a contract and, optionally, of its state."""

import os
import pathlib
import types
from typing import Any, cast

import pydantic

from contraqctor._typing import ErrorOnLoad

from .base import DataStream, StreamPath
from .collection import Collection, Dataset, DynamicCollection
from .metadata import BaseMetadata

__all__ = ["describe_contract"]

SCHEMA_VERSION = 1
"""Version of the ``describe()`` output format."""


def describe_contract(
    target: DataStream[Any] | type[Collection], *, check_presence: bool = True, sizes: bool = False
) -> dict[str, Any]:
    """Describe a contract as a JSON-safe dictionary.

    Everything except ``state`` (and the ``children`` of dynamic collections) depends only on the
    contract class. Describing never loads data.

    The top level holds ``schema_version``, ``metadata`` and the description of ``target``. When
    ``target`` has exactly one direct metadata child (a ``BaseMetadata``), that child is described under
    ``metadata`` and left out of ``children``; otherwise ``metadata`` is None.

    A ``Dataset`` node also reports ``version`` (its class version) and ``best_effort`` (the
    message of the best-effort range ``ContractVersions.open`` used for it, else None).

    Each node reports ``optional`` (True when the node is optional, by its own tag or inherited
    from an ancestor tagged ``optional(..., include_children=True)``) and ``optional_children``
    (True only on the node that was tagged with ``include_children=True``).

    Args:
        target: A stream (usually a dataset instance), or a ``Collection`` subclass. A class is
            described as ``cls()`` with ``check_presence=False``.
        check_presence: Whether to report each stream's ``state`` (resolved path and load status).
            When False, ``resolved_path`` is never touched.
        sizes: Whether to report ``state.size_bytes`` for streams whose resolved path is a file.

    Returns:
        The description; see the ``describe()`` output format.

    Raises:
        TypeError: If ``target`` is neither a stream nor a ``Collection`` subclass.

    Examples:
        ```python
        describe_contract(VrForaging)                 # the contract alone, no disk access
        describe_contract(VrForaging("session"))      # plus the state of every stream
        ```
    """
    if isinstance(target, type):
        if not issubclass(target, Collection):
            raise TypeError(f"Expected a stream or a Collection subclass, got {target!r}.")
        target, check_presence = target(), False
    if not isinstance(target, DataStream):
        raise TypeError(f"Expected a stream or a Collection subclass, got {type(target).__name__}.")
    children = _children(target)
    metadata = [child for child in children or [] if isinstance(child, BaseMetadata)]
    split = metadata[0] if len(metadata) == 1 else None
    description: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "metadata": None
        if split is None
        else _describe_node(
            split, check_presence=check_presence, sizes=sizes, attribute=_child_attributes(target).get(id(split))
        ),
    }
    description.update(_describe_node(target, check_presence=check_presence, sizes=sizes, exclude=split))
    return description


def _qualified_name(obj: Any) -> str:
    """Return ``module.QualName`` of a class or callable.

    Args:
        obj: A class or callable.

    Returns:
        The qualified name.
    """
    qualname = getattr(obj, "__qualname__", None)
    if not isinstance(qualname, str):
        obj = type(obj)
        qualname = obj.__qualname__
    module = getattr(obj, "__module__", None)
    return f"{module}.{qualname}" if module else qualname


def _to_json(value: Any) -> Any:
    """Convert a setting value to a JSON-safe value.

    A class or callable becomes ``"module.QualName"``; a module its ``__name__``; a pydantic
    model ``{"type": "module.QualName", **model_dump(mode="json")}``; a tuple or list a list; a
    dict a dict (keys as strings); ``None``, ``bool``, ``int``, ``float`` and ``str`` stay as
    they are; anything else becomes its ``repr()``.

    Args:
        value: The value to convert.

    Returns:
        The JSON-safe value.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, types.ModuleType):
        return value.__name__
    if isinstance(value, pydantic.BaseModel):
        return {"type": _qualified_name(type(value)), **value.model_dump(mode="json")}
    if isinstance(value, (tuple, list)):
        return [_to_json(item) for item in cast(list[Any], value)]
    if isinstance(value, dict):
        return {str(key): _to_json(item) for key, item in cast(dict[Any, Any], value).items()}
    if isinstance(value, type) or callable(value):
        return _qualified_name(value)
    return repr(value)


def _path_text(path: os.PathLike[str]) -> str:
    """Return the POSIX form of a path object.

    Args:
        path: A path object.

    Returns:
        The path with forward slashes.
    """
    as_posix = getattr(path, "as_posix", None)
    if callable(as_posix):
        return str(as_posix())
    return pathlib.PurePath(os.fspath(path)).as_posix()


def _kind(node: DataStream[Any]) -> str:
    """Return the kind of a node.

    Args:
        node: The stream.

    Returns:
        ``"collection"``, ``"dynamic"`` or ``"stream"``.
    """
    if isinstance(node, Collection):
        return "collection"
    if isinstance(node, DynamicCollection):
        return "dynamic"
    return "stream"


def _aliases(node: DataStream[Any]) -> list[dict[str, Any]]:
    """Return the aliases that point to ``node`` in its parent collection.

    Args:
        node: The stream.

    Returns:
        ``{"name", "deprecated"}`` entries, in declaration order.
    """
    parent = node.parent
    if not isinstance(parent, Collection):
        return []
    attr = next((a for a, child in parent._children.items() if child is node), None)
    return [
        {"name": alias_name, "deprecated": is_deprecated}
        for alias_name, (target_attr, is_deprecated) in type(parent)._alias_targets.items()
        if target_attr == attr
    ]


def _children(node: DataStream[Any]) -> list[DataStream[Any]] | None:
    """Return the children to describe, without loading.

    Args:
        node: The stream.

    Returns:
        The children of a collection, the children of a loaded dynamic collection, else None.
    """
    if isinstance(node, Collection):
        return list(node._children.values())
    if isinstance(node, DynamicCollection):
        return list(cast(list[DataStream[Any]], node._data)) if node.has_data else None
    return None


def _child_attributes(node: DataStream[Any]) -> dict[int, str]:
    """Return the attribute name of each child of a node, keyed by ``id(child)``.

    Declared children are reached by the attribute they are declared under; children of a dynamic
    collection by the snake_case form of their name, when that form is a usable attribute.

    Args:
        node: The parent stream.

    Returns:
        ``id(child)`` mapped to its attribute name; children reachable only by ``[name]`` are left out.
    """
    if isinstance(node, Collection):
        return {id(child): attr for attr, child in node._children.items()}
    if isinstance(node, DynamicCollection) and node.has_data:
        return {id(child): attr for attr, child in node._attr_index.items()}
    return {}


def _status(node: DataStream[Any]) -> str:
    """Return the load status of a node, without loading.

    Args:
        node: The stream.

    Returns:
        ``"absent"``, ``"error"``, ``"loaded"`` or ``"unloaded"``.
    """
    if node.is_absent:
        return "absent"
    if node.has_error:
        return "error"
    if node.has_data:
        return "loaded"
    return "unloaded"


def _fallback_used(node: DataStream[Any], resolved: StreamPath | None) -> bool:
    """Whether the stream's chosen ``Paths`` candidate is a fallback rather than the primary.

    Decided from the stream's own choice, not from the path text; touches no disk.

    Args:
        node: The stream.
        resolved: Its resolved path, or None if it could not be resolved.

    Returns:
        True if a candidate other than the primary is in use.
    """
    candidates = node._path_candidates
    if resolved is None or len(candidates) < 2 or node._chosen_path is None:
        return False
    try:
        return node._chosen_path != node._join(candidates[0])
    except OSError:
        return False


def _state(node: DataStream[Any], *, sizes: bool) -> dict[str, Any]:
    """Describe the state of a node: resolved path, status, error and size.

    Resolving the path may pick a ``Paths`` candidate (one ``exists()`` per candidate); nothing is read.

    Args:
        node: The stream.
        sizes: Whether to report the size of a resolved file.

    Returns:
        The ``state`` entry.
    """
    resolved: StreamPath | None = None
    path_error: OSError | None = None
    try:
        resolved = node.resolved_path
    except ValueError:
        pass
    except OSError as exc:  # an unreachable store must not break describing or rendering
        path_error = exc
    status = _status(node)
    error = None
    if status == "error":
        exception = cast(ErrorOnLoad, node._data).exception
        error = {"type": type(exception).__name__, "message": str(exception)}
    elif path_error is not None:
        error = {"type": type(path_error).__name__, "message": str(path_error)}
    size = None
    if sizes and resolved is not None:
        try:
            if resolved.is_file():
                size = resolved.stat().st_size
        except OSError:
            size = None
    return {
        "resolved_path": None if resolved is None else _path_text(resolved),
        "fallback_used": _fallback_used(node, resolved),
        "status": status,
        "error": error,
        "size_bytes": size,
    }


def _describe_node(
    node: DataStream[Any],
    *,
    check_presence: bool,
    sizes: bool,
    exclude: DataStream[Any] | None = None,
    attribute: str | None = None,
) -> dict[str, Any]:
    """Describe one node and its children.

    Args:
        node: The stream.
        check_presence: Whether to include ``state``.
        sizes: Whether to include file sizes in ``state``.
        exclude: A child left out of ``children`` (the metadata described separately).
        attribute: The attribute the parent exposes this node under (None for the root, or a
            child reachable only by ``[name]``).

    Returns:
        The node's description (without ``schema_version``).
    """
    data_type = node._data_type()
    has_parent = node.parent is not None
    children = _children(node)
    if children is not None and exclude is not None:
        children = [child for child in children if child is not exclude]
    attributes = _child_attributes(node)
    description: dict[str, Any] = {
        "name": node.name,
        "attribute": attribute,
        "type": _qualified_name(type(node)),
        "kind": _kind(node),
        "data_type": None if data_type is None else _qualified_name(data_type),
        "path": _path_text(node.path) if has_parent and node.path is not None else None,
        "path_candidates": [_path_text(c) for c in node.path_candidates] if has_parent else [],
        "aliases": _aliases(node),
        "description": node.description,
        "optional": node.optional,
        "optional_children": node.optional_children,
        "settings": _to_json(node._settings()),
        "details": _to_json(node._describe_details()),
        "state": _state(node, sizes=sizes) if check_presence else None,
        "children": None
        if children is None
        else [
            _describe_node(child, check_presence=check_presence, sizes=sizes, attribute=attributes.get(id(child)))
            for child in children
        ],
    }
    if isinstance(node, Dataset):
        description["version"] = node.version
        description["best_effort"] = node.best_effort
    return description
