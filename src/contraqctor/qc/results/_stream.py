"""Find the data stream a QC suite checks and its path in the contract."""

from typing import TYPE_CHECKING, Any

from ...contract.base import DataStream
from ...contract.collection import DynamicCollection
from ...contract.utils import _child_attributes
from ._model import StreamRef

if TYPE_CHECKING:
    from ..base import Suite


def primary_stream(suite: "Suite") -> DataStream[Any] | None:
    """Return the data stream a suite checks.

    The suite's ``stream`` attribute wins when it is a data stream; otherwise the
    first data stream among the suite's attributes, in insertion order.

    Args:
        suite: The QC suite.

    Returns:
        The stream, or None when the suite holds no data stream.
    """
    attributes = vars(suite)
    explicit = attributes.get("stream")
    if isinstance(explicit, DataStream):
        return explicit
    return next((value for value in attributes.values() if isinstance(value, DataStream)), None)


def _attribute_name(node: DataStream[Any]) -> str:
    """Return the attribute name a node is reached by in its parent, falling back to its name.

    Args:
        node: The stream.

    Returns:
        The attribute name of the node in its parent, or its name.
    """
    parent = node.parent
    if parent is None:
        return node.name
    return _child_attributes(parent).get(id(node), node.name)


def stream_ref(suite: "Suite") -> StreamRef | None:
    """Return the contract path of the stream a suite checks.

    Names run from the dataset root down to the stream. They are cut at the first
    child of a dynamic collection: attribute names up to and including the dynamic
    collection form ``path``; the raw names of the nodes below it, the keys used to
    index it (``ds["FaceCamera"]``), form ``instance``.

    Args:
        suite: The QC suite.

    Returns:
        The stream reference, or None when the suite holds no data stream.
    """
    stream = primary_stream(suite)
    if stream is None:
        return None
    chain: list[DataStream[Any]] = []
    node: DataStream[Any] | None = stream
    while node is not None:
        chain.append(node)
        node = node.parent
    chain.reverse()
    if len(chain) == 1:
        return StreamRef(path=[_attribute_name(stream)])
    nodes = chain[1:]
    names = [_attribute_name(n) for n in nodes]
    for i, n in enumerate(nodes):
        if isinstance(n.parent, DynamicCollection):
            instance = [m.name for m in nodes[i:]]
            if i == 0:
                return StreamRef(path=[_attribute_name(chain[0])], instance=instance)
            return StreamRef(path=names[:i], instance=instance)
    return StreamRef(path=names)
