"""Work out the metrics, tables, data and exportables of a QC :class:`Result`.

Rules:

* A number or bool returned as ``result`` becomes the metric ``value``.
* A ``result`` that is a flat dictionary (every value a number or bool) becomes
  one metric per key.
* A list of row dictionaries becomes a table: ``result`` itself under the key
  ``result``, or any value of a ``result`` / ``context`` dictionary under its key.
* :class:`ContextExportableObj` values in ``context`` become exportables.
* A scalar in ``context`` whose key and value match a metric is dropped.
* Everything else is converted to JSON-compatible data
  (``{"result": ..., "context": ...}``): numpy values become Python values,
  arrays become lists, NaN and infinities become ``None`` and anything else is
  replaced by its ``repr`` with a logged warning.
* Metrics, tables and metric specs given explicitly on the :class:`Result` win
  over inferred ones with the same key.
* A table from ``result`` wins over a ``context`` table with the same key; an
  explicit metric that is not a number or bool becomes ``None`` with a warning.
"""

import dataclasses
import logging
import math
import numbers
import typing as t

import numpy as np

from .._context_extensions import ContextExportableObj
from ._model import MetricSpec

if t.TYPE_CHECKING:
    from ..base import Result

logger = logging.getLogger("contraqctor.qc")

Scalar = t.Union[float, int, bool, None]

_MISSING = object()


@dataclasses.dataclass
class Outputs:
    """What a QC result produced, split by kind.

    Attributes:
        metrics: Scalar values the test measured, by name.
        tables: Tables (lists of row dictionaries) the test produced, by name.
        metric_specs: Units and expected ranges of the metrics, by metric name.
        data: Remaining JSON-compatible content, as ``{"result": ..., "context": ...}``
            with only the non-empty parts; ``None`` when nothing remains.
        exportables: Objects to export as artifacts, by name.
    """

    metrics: dict[str, Scalar]
    tables: dict[str, list[dict[str, t.Any]]]
    metric_specs: dict[str, MetricSpec]
    data: t.Any
    exportables: dict[str, ContextExportableObj]


def _is_number(value: t.Any) -> bool:
    """Whether ``value`` is a real number or bool, numpy scalars included."""
    if isinstance(value, (bool, np.bool_)):
        return True
    return isinstance(value, (numbers.Real, np.number)) and not isinstance(value, np.complexfloating)


def _to_scalar(value: t.Any) -> Scalar:
    """Convert a number or bool to a plain Python scalar; NaN and infinities become ``None``."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (numbers.Integral, np.integer)):
        return int(value)
    value = float(value)
    return value if math.isfinite(value) else None


def _is_flat_dict(value: t.Any) -> bool:
    """Whether ``value`` is a non-empty dictionary whose values are all numbers or bools."""
    return isinstance(value, dict) and len(value) > 0 and all(_is_number(v) for v in value.values())


def _is_cell(value: t.Any) -> bool:
    """Whether ``value`` can be a table cell: a string, number, bool or ``None``."""
    return value is None or isinstance(value, str) or _is_number(value)


def _is_records(value: t.Any) -> bool:
    """Whether ``value`` is a non-empty list of dictionaries with only table cells as values."""
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(isinstance(row, dict) and all(_is_cell(c) for c in row.values()) for row in value)
    )


def _to_cell(value: t.Any) -> t.Any:
    """Convert a table cell to a plain Python value."""
    if value is None:
        return None
    if isinstance(value, str):
        return str(value)
    if _is_number(value):
        return _to_scalar(value)
    return _repr_with_warning(value)


def _to_rows(records: t.Iterable[t.Mapping[str, t.Any]]) -> list[dict[str, t.Any]]:
    """Convert rows of a table to plain Python values."""
    return [{str(k): _to_cell(v) for k, v in row.items()} for row in records]


def _to_json(value: t.Any) -> t.Any:
    """Convert ``value`` to JSON-compatible data, falling back to ``repr`` with a warning."""
    if value is None:
        return None
    if isinstance(value, str):
        return str(value)
    if _is_number(value):
        return _to_scalar(value)
    if isinstance(value, np.ndarray):
        return _to_json(value.tolist())
    if isinstance(value, dict):
        return {str(k): _to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(v) for v in value]
    return _repr_with_warning(value)


def _repr_with_warning(value: t.Any) -> str:
    """Return the ``repr`` of a value that has no JSON form, logging a warning."""
    logger.warning("QC result value of type %s is not JSON-compatible; storing its repr.", type(value).__name__)
    return repr(value)


def _is_duplicate(value: t.Any, metric: t.Any) -> bool:
    """Whether a context scalar repeats a metric: same non-``None`` value and same type."""
    converted = _to_scalar(value)
    return converted is not None and type(converted) is type(metric) and converted == metric


def _split_result(value: t.Any, metrics: dict[str, Scalar], tables: dict[str, list[dict[str, t.Any]]]) -> t.Any:
    """Move the metrics and tables of a test's ``result`` into ``metrics`` and ``tables``.

    Args:
        value: The value the test returned.
        metrics: Metrics found so far; updated in place.
        tables: Tables found so far; updated in place.

    Returns:
        The JSON-compatible remainder of ``value``, or ``None`` when nothing remains.
    """
    if value is None:
        return None
    if _is_number(value):
        metrics["value"] = _to_scalar(value)
        return None
    if _is_flat_dict(value):
        metrics.update({str(k): _to_scalar(v) for k, v in value.items()})
        return None
    if _is_records(value):
        tables["result"] = _to_rows(value)
        return None
    if isinstance(value, dict):
        rest: dict[str, t.Any] = {}
        for key, item in value.items():
            if _is_records(item):
                tables[str(key)] = _to_rows(item)
            else:
                rest[str(key)] = _to_json(item)
        return rest or None
    return _to_json(value)


def _split_context(
    context: t.Any,
    metrics: dict[str, Scalar],
    tables: dict[str, list[dict[str, t.Any]]],
    exportables: dict[str, ContextExportableObj],
) -> t.Any:
    """Move the tables and exportables of a test's ``context`` into ``tables`` and ``exportables``.

    Scalars whose key and value match a metric are dropped.

    Args:
        context: The context of the result.
        metrics: Metrics of the result, used to drop duplicated scalars.
        tables: Tables found so far; updated in place.
        exportables: Exportables found so far; updated in place.

    Returns:
        The JSON-compatible remainder of ``context``, or ``None`` when nothing remains.
    """
    if context is None:
        return None
    if isinstance(context, ContextExportableObj):
        exportables["asset"] = context
        return None
    if _is_records(context):
        tables.setdefault("context", _to_rows(context))
        return None
    if not isinstance(context, dict):
        return _to_json(context)
    rest: dict[str, t.Any] = {}
    for raw_key, item in context.items():
        key = str(raw_key)
        if isinstance(item, ContextExportableObj):
            exportables[key] = item
        elif _is_records(item):
            tables.setdefault(key, _to_rows(item))
        elif not (_is_number(item) and _is_duplicate(item, metrics.get(key, _MISSING))):
            rest[key] = _to_json(item)
    return rest or None


def _explicit_metrics(explicit: t.Optional[t.Mapping[str, t.Any]]) -> dict[str, Scalar]:
    """Convert metrics given explicitly on a result to plain Python scalars.

    Args:
        explicit: The metrics given on the result, if any.

    Returns:
        dict[str, Scalar]: The metrics; values that are not numbers or bools become ``None``.
    """
    metrics: dict[str, Scalar] = {}
    for key, item in (explicit or {}).items():
        if item is not None and not _is_number(item):
            logger.warning("Explicit metric %r is not a number or bool; storing None.", key)
        metrics[str(key)] = _to_scalar(item) if _is_number(item) else None
    return metrics


def _explicit_tables(explicit: t.Optional[t.Mapping[str, t.Any]]) -> dict[str, list[dict[str, t.Any]]]:
    """Convert tables given explicitly on a result to rows of plain Python values.

    Args:
        explicit: The tables given on the result, if any.

    Returns:
        dict[str, list[dict[str, Any]]]: The tables; values that are not lists of
        dictionaries are skipped with a warning.
    """
    tables: dict[str, list[dict[str, t.Any]]] = {}
    for key, rows in (explicit or {}).items():
        if not (isinstance(rows, list) and all(isinstance(row, dict) for row in rows)):
            logger.warning("Explicit table %r is not a list of dictionaries; skipping it.", key)
            continue
        tables[str(key)] = _to_rows(rows)
    return tables


def infer_outputs(result: "Result") -> Outputs:
    """Work out the metrics, tables, data and exportables of a QC result.

    Args:
        result: The result to inspect.

    Returns:
        Outputs: The metrics, tables, metric specs, data and exportables of the result.
    """
    metrics: dict[str, Scalar] = {}
    tables: dict[str, list[dict[str, t.Any]]] = {}
    exportables: dict[str, ContextExportableObj] = {}

    result_data = _split_result(result.result, metrics, tables)
    metrics.update(_explicit_metrics(result.metrics))
    context_data = _split_context(result.context, metrics, tables, exportables)
    tables.update(_explicit_tables(result.tables))

    data = {k: v for k, v in (("result", result_data), ("context", context_data)) if v is not None}
    return Outputs(
        metrics=metrics,
        tables=tables,
        metric_specs={str(k): v for k, v in (result.metric_specs or {}).items()},
        data=data or None,
        exportables=exportables,
    )
