"""A Parquet cache of the QC results of many sessions.

The cache is a folder holding one sub-folder per table (``sessions``, ``results`` and
``metrics``) of Parquet part files, and a ``manifest.json`` listing the parts of each
table, relative to the cache folder and ``/``-separated. Parts are appended by
:func:`append_to_cache` and merged by :func:`compact_cache`; both write the parts
before the manifest, so a reader that follows the manifest never sees a missing part.
:func:`compact_cache` does not delete the parts it replaces at once: it lists them
under ``retired`` in the manifest and deletes them on a later call, so a reader still
holding the previous manifest can finish. Anyone copying a cache (for example to an
object store) must copy the part files before ``manifest.json``.

Paths may be ``str``, ``os.PathLike`` or any pathlib-like object (for example an
fsspec-backed ``UPath``); only ``/``, ``mkdir``, ``exists``, ``read_text``,
``write_text``, ``read_bytes``, ``write_bytes`` and ``unlink`` are used on them.

Writing and compacting need ``pyarrow`` (the ``contraqctor[cache]`` extra);
:func:`cache_rows` and :func:`read_manifest` do not.
"""

import datetime
import json
import logging
import secrets
import typing as t
from collections.abc import Callable, Iterable
from pathlib import Path

from ._model import RESULTS_FOLDER, ResultEntry, ResultsFile
from ._reader import _results_root, read_results
from ._writer import _as_path

logger = logging.getLogger("contraqctor.qc")

__all__ = [
    "CACHE_FORMAT_VERSION",
    "append_to_cache",
    "build_cache",
    "cache_rows",
    "compact_cache",
    "read_manifest",
]

CACHE_FORMAT_VERSION = 1
MANIFEST_FILE = "manifest.json"
RETIRE_AFTER = datetime.timedelta(hours=24)
TABLES = ("sessions", "results", "metrics")
# Rows per Parquet row group. Parts are sorted by session_id, so each row group covers a narrow range of sessions
# and a reader that filters on session_id (over HTTP range requests) skips the row groups that cannot match.
ROW_GROUP_SIZE = 20_000

_STRING, _INT32, _FLOAT64, _TIMESTAMP, _STRINGS = "string", "int32", "float64", "timestamp", "list<string>"

_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "sessions": [
        ("run_id", _STRING),
        ("session_id", _STRING),
        ("asset_name", _STRING),
        ("location", _STRING),
        ("created", _TIMESTAMP),
        ("contract_name", _STRING),
        ("contract_version", _STRING),
        ("contraqctor_version", _STRING),
        ("passed", _INT32),
        ("failed", _INT32),
        ("warning", _INT32),
        ("skipped", _INT32),
        ("error", _INT32),
        ("subject_id", _STRING),
        ("session_name", _STRING),
        ("session_date", _TIMESTAMP),
        ("rig_name", _STRING),
        ("computer_name", _STRING),
        ("experimenter", _STRINGS),
    ],
    "results": [
        ("run_id", _STRING),
        ("session_id", _STRING),
        ("key", _STRING),
        ("group", _STRING),
        ("suite", _STRING),
        ("test", _STRING),
        ("stream_path", _STRING),
        ("instance", _STRING),
        ("status", _STRING),
        ("message", _STRING),
        ("artifact_count", _INT32),
    ],
    "metrics": [
        ("run_id", _STRING),
        ("session_id", _STRING),
        ("key", _STRING),
        ("instance", _STRING),
        ("name", _STRING),
        ("value", _FLOAT64),
        ("unit", _STRING),
        ("min", _FLOAT64),
        ("max", _FLOAT64),
    ],
}


def _pyarrow() -> tuple[t.Any, t.Any, t.Any]:
    """Import pyarrow, its Parquet module and its compute module.

    Returns:
        The ``pyarrow``, ``pyarrow.parquet`` and ``pyarrow.compute`` modules.

    Raises:
        ImportError: If pyarrow is not installed.
    """
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError(
            "The QC results cache needs pyarrow; install it with `pip install contraqctor[cache]`."
        ) from error
    return pa, pq, pc


def _schema(pa: t.Any, table: str) -> t.Any:
    """Return the pyarrow schema of a cache table.

    Args:
        pa: The ``pyarrow`` module.
        table: Name of the table.

    Returns:
        The schema.
    """
    types = {
        _STRING: pa.string(),
        _INT32: pa.int32(),
        _FLOAT64: pa.float64(),
        _TIMESTAMP: pa.timestamp("us", tz="UTC"),
        _STRINGS: pa.list_(pa.string()),
    }
    return pa.schema([pa.field(name, types[kind]) for name, kind in _COLUMNS[table]])


def _text(value: t.Any) -> t.Optional[str]:
    """Return ``value`` as a string, or None when it is None."""
    return None if value is None else str(value)


def _names(value: t.Any) -> t.Optional[list[str]]:
    """Return the names in a list of strings or a single string, or None when there are none.

    Names are stripped of surrounding whitespace and empty ones are dropped. Missing
    metadata, an empty string and an empty list all give None, never an empty list, so a
    reader tests for "no experimenter" with ``IS NULL`` only.

    Args:
        value: A string, a list of strings, or anything else.

    Returns:
        The names, or None.
    """
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return None
    names = [str(name).strip() for name in value if name is not None]
    names = [name for name in names if name]
    return names or None


def _timestamp(value: t.Any) -> t.Optional[datetime.datetime]:
    """Parse a timezone-aware timestamp.

    A timestamp without a timezone is not assumed to be UTC: it gives None.

    Args:
        value: A datetime, an ISO 8601 string, or anything else.

    Returns:
        The timestamp in UTC, or None if ``value`` is not a timezone-aware datetime or
        a parsable string with an offset.
    """
    if isinstance(value, str):
        try:
            value = datetime.datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime.datetime):
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return None
    return value.astimezone(datetime.timezone.utc)


def _metric_value(value: t.Any) -> t.Optional[float]:
    """Return a metric value as a float: bools become 0/1 and None stays None."""
    return None if value is None else float(value)


def _instance(entry: ResultEntry) -> str:
    """Return the ``/``-joined instance keys of a result, empty when it has none."""
    return "/".join(entry.stream.instance) if entry.stream is not None else ""


def _created_text(results: ResultsFile) -> str:
    """Return ``created`` exactly as it is written to ``results.json`` (UTC, ending in ``Z``)."""
    return results.model_dump(mode="json", include={"created"})["created"]


def cache_rows(
    results: ResultsFile, *, session_id: str, asset_name: str, location: str
) -> dict[str, list[dict[str, t.Any]]]:
    """Flatten a results file to the rows of the cache tables.

    Args:
        results: The results file.
        session_id: Identifier of the session the results belong to.
        asset_name: Name of the data asset holding the results.
        location: Where the results folder is.

    Returns:
        The rows of the ``sessions``, ``results`` and ``metrics`` tables, by table name.
        The ``run_id`` of every row is ``"{session_id}@{created}"``, with ``created`` as
        written in ``results.json``.
    """
    run_id = f"{session_id}@{_created_text(results)}"
    session = results.session or {}
    rig = results.rig or {}
    contract = results.contract
    summary = results.summary
    sessions = [
        {
            "run_id": run_id,
            "session_id": session_id,
            "asset_name": asset_name,
            "location": location,
            "created": results.created,
            "contract_name": contract.name if contract is not None else None,
            "contract_version": contract.version if contract is not None else None,
            "contraqctor_version": results.contraqctor_version,
            "passed": summary.passed,
            "failed": summary.failed,
            "warning": summary.warning,
            "skipped": summary.skipped,
            "error": summary.error,
            "subject_id": _text(session.get("subject")),
            "session_name": _text(session.get("session_name")),
            "session_date": _timestamp(session.get("date")),
            "rig_name": _text(rig.get("rig_name")),
            "computer_name": _text(rig.get("computer_name")),
            "experimenter": _names(session.get("experimenter")),
        }
    ]
    rows: list[dict[str, t.Any]] = []
    metrics: list[dict[str, t.Any]] = []
    for entry in results.results:
        key, instance = entry.key, _instance(entry)
        rows.append(
            {
                "run_id": run_id,
                "session_id": session_id,
                "key": key,
                "group": entry.group,
                "suite": entry.suite,
                "test": entry.test,
                "stream_path": ".".join(entry.stream.path) if entry.stream is not None else None,
                "instance": instance,
                "status": entry.status,
                "message": entry.message,
                "artifact_count": len(entry.artifacts),
            }
        )
        for name, value in entry.metrics.items():
            spec = entry.metric_specs.get(name)
            metrics.append(
                {
                    "run_id": run_id,
                    "session_id": session_id,
                    "key": key,
                    "instance": instance,
                    "name": name,
                    "value": _metric_value(value),
                    "unit": spec.unit if spec is not None else None,
                    "min": spec.min if spec is not None else None,
                    "max": spec.max if spec is not None else None,
                }
            )
    return {"sessions": sessions, "results": rows, "metrics": metrics}


def read_manifest(cache_dir: t.Any) -> dict[str, t.Any]:
    """Read the manifest of a cache.

    Args:
        cache_dir: The cache folder: a ``str``, ``os.PathLike`` or pathlib-like object.

    Returns:
        The manifest: ``format_version``, ``tables`` (the part paths of each table,
        relative to the cache folder), ``updated`` (ISO 8601 UTC string, None for a
        new cache) and ``retired`` (parts replaced by a compaction and not yet deleted,
        as ``{"path": ..., "retired": ISO 8601 UTC string}``; empty when absent), plus any
        other keys found in the file.

    Raises:
        ValueError: If the manifest has an unknown ``format_version``.
    """
    path = _as_path(cache_dir) / MANIFEST_FILE
    if not path.exists():
        return {
            "format_version": CACHE_FORMAT_VERSION,
            "tables": {table: [] for table in TABLES},
            "updated": None,
            "retired": [],
        }
    manifest = json.loads(path.read_text(encoding="utf-8"))
    version = manifest.get("format_version")
    if version != CACHE_FORMAT_VERSION:
        raise ValueError(f"Unsupported cache format_version {version!r}; expected {CACHE_FORMAT_VERSION}.")
    tables = manifest.setdefault("tables", {})
    for table in TABLES:
        tables.setdefault(table, [])
    manifest.setdefault("updated", None)
    manifest.setdefault("retired", [])
    return manifest


def _write_manifest(root: t.Any, manifest: dict[str, t.Any]) -> None:
    """Write a manifest, stamping it with the current UTC time.

    Args:
        root: The cache folder.
        manifest: The manifest to write.
    """
    manifest["updated"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (root / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _part_stem() -> str:
    """Return a new, unique part file stem: ``part-{UTC timestamp}-{8 hex}``."""
    now = datetime.datetime.now(datetime.timezone.utc)
    return f"part-{now.strftime('%Y%m%dT%H%M%S%fZ')}-{secrets.token_hex(4)}"


def _resolve(root: t.Any, relative: str) -> t.Any:
    """Return the path of a ``/``-separated path relative to the cache folder."""
    path = root
    for part in relative.split("/"):
        path = path / part
    return path


def _write_part(root: t.Any, table_name: str, stem: str, table: t.Any) -> str:
    """Write a Parquet part of a table, sorted by ``session_id`` in row groups of ``ROW_GROUP_SIZE`` rows.

    Sorting keeps the rows of a session together, so the row group statistics let a reader
    that filters on ``session_id`` skip the row groups that cannot hold it.

    Args:
        root: The cache folder.
        table_name: Name of the table.
        stem: Stem of the part file.
        table: The pyarrow table to write.

    Returns:
        The part path relative to the cache folder.
    """
    pa, pq, _ = _pyarrow()
    buffer = pa.BufferOutputStream()
    table = table.sort_by([("session_id", "ascending"), ("run_id", "ascending")])
    pq.write_table(table, buffer, row_group_size=ROW_GROUP_SIZE)
    folder = root / table_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.parquet").write_bytes(buffer.getvalue().to_pybytes())
    return f"{table_name}/{stem}.parquet"


def _read_part(root: t.Any, relative: str, schema: t.Any) -> t.Any:
    """Read a Parquet part of a table, cast to the table schema.

    A column the part lacks (it was written before the column was added, such as
    ``sessions.experimenter``) is read as nulls.

    Args:
        root: The cache folder.
        relative: The part path relative to the cache folder.
        schema: The table schema.

    Returns:
        The pyarrow table.
    """
    pa, pq, _ = _pyarrow()
    data = _resolve(root, relative).read_bytes()
    table = pq.read_table(pa.BufferReader(data))
    for field in schema:
        if field.name not in table.column_names:
            table = table.append_column(field.name, pa.nulls(table.num_rows, type=field.type))
    return table.select(schema.names).cast(schema)


def append_to_cache(cache_dir: t.Any, entries: Iterable[tuple[ResultsFile, str, str, str]]) -> str:
    """Append results to a cache as one new part per table, then update the manifest.

    Args:
        cache_dir: The cache folder: a ``str``, ``os.PathLike`` or pathlib-like object.
        entries: ``(results, session_id, asset_name, location)`` tuples.

    Returns:
        The stem of the new part files.

    Raises:
        ImportError: If pyarrow is not installed.
        ValueError: If the existing manifest has an unknown ``format_version``.
    """
    pa, _, _ = _pyarrow()
    root = _as_path(cache_dir)
    manifest = read_manifest(root)
    rows: dict[str, list[dict[str, t.Any]]] = {table: [] for table in TABLES}
    for results, session_id, asset_name, location in entries:
        for table, table_rows in cache_rows(
            results, session_id=session_id, asset_name=asset_name, location=location
        ).items():
            rows[table].extend(table_rows)
    stem = _part_stem()
    for table in TABLES:
        part = _write_part(root, table, stem, pa.Table.from_pylist(rows[table], schema=_schema(pa, table)))
        manifest["tables"][table].append(part)
    _write_manifest(root, manifest)
    return stem


def _latest_runs(sessions: t.Any) -> set[str]:
    """Return the run of each session with the greatest ``created``.

    Args:
        sessions: The ``sessions`` table.

    Returns:
        The ``run_id`` of the latest run of each session.
    """
    latest: dict[str, tuple[datetime.datetime, str]] = {}
    for row in sessions.select(["run_id", "session_id", "created"]).to_pylist():
        current = latest.get(row["session_id"])
        if current is None or row["created"] > current[0]:
            latest[row["session_id"]] = (row["created"], row["run_id"])
    return {run_id for _, run_id in latest.values()}


def _expired(manifest: dict[str, t.Any], now: datetime.datetime, retire_after: datetime.timedelta) -> list[str]:
    """Split off the retired parts old enough to delete, keeping the others in the manifest.

    A retired part that a table lists again, or whose retirement time cannot be read,
    is never deleted.

    Args:
        manifest: The manifest; its ``retired`` list is updated in place.
        now: The current UTC time.
        retire_after: How long a part stays retired before it is deleted.

    Returns:
        The paths of the parts to delete.
    """
    listed = {part for table in TABLES for part in manifest["tables"][table]}
    expired: list[str] = []
    remaining: list[t.Any] = []
    for item in manifest["retired"]:
        path = item.get("path") if isinstance(item, dict) else None
        retired = _timestamp(item.get("retired")) if isinstance(item, dict) else None
        if isinstance(path, str) and retired is not None and path not in listed and now - retired >= retire_after:
            expired.append(path)
        elif isinstance(path, str) and path in listed:
            continue
        else:
            remaining.append(item)
    manifest["retired"] = remaining
    return expired


def compact_cache(cache_dir: t.Any, *, retire_after: datetime.timedelta = RETIRE_AFTER) -> None:
    """Merge the parts of each table into one, keeping only the latest run of each session.

    The latest run of a session is the one with the greatest ``created``; a run found in
    several parts is kept from the first of them only. The merged parts are written
    first, then the manifest is rewritten to list only them. The replaced parts are not
    deleted: they are added to the manifest's ``retired`` list, and deleted by a later
    call once they have been retired for at least ``retire_after``. This gives readers
    that loaded the previous manifest time to finish.

    Args:
        cache_dir: The cache folder: a ``str``, ``os.PathLike`` or pathlib-like object.
        retire_after: How long a replaced part is kept before a later compaction deletes
            it. Defaults to 24 hours.

    Raises:
        ImportError: If pyarrow is not installed.
        ValueError: If the manifest has an unknown ``format_version``.
    """
    pa, _, pc = _pyarrow()
    root = _as_path(cache_dir)
    manifest = read_manifest(root)
    now = datetime.datetime.now(datetime.timezone.utc)
    old_parts = {table: list(manifest["tables"][table]) for table in TABLES}
    sessions = pa.concat_tables(
        [_read_part(root, part, _schema(pa, "sessions")) for part in old_parts["sessions"]]
        or [_schema(pa, "sessions").empty_table()]
    )
    keep = _latest_runs(sessions)
    stem = _part_stem()
    new_parts: dict[str, str] = {}
    for table in TABLES:
        schema = _schema(pa, table)
        kept, seen = [], set()
        for part in old_parts[table]:
            data = _read_part(root, part, schema)
            wanted = pa.array(sorted(keep - seen), type=pa.string())
            data = data.filter(pc.is_in(data["run_id"], value_set=wanted))
            seen.update(data["run_id"].to_pylist())
            kept.append(data)
        merged = pa.concat_tables(kept) if kept else schema.empty_table()
        new_parts[table] = _write_part(root, table, stem, merged)
    for table in TABLES:
        manifest["tables"][table] = [new_parts[table]]
    expired = _expired(manifest, now, retire_after)
    stamp = now.isoformat()
    for table in TABLES:
        for part in old_parts[table]:
            if part != new_parts[table]:
                manifest["retired"].append({"path": part, "retired": stamp})
    _write_manifest(root, manifest)
    for part in expired:
        path = _resolve(root, part)
        try:
            if path.exists():
                path.unlink()
        except OSError as error:
            logger.warning("Could not delete the retired cache part %s: %s.", part, error)


def _asset_name(root: t.Any) -> str:
    """Return the name of the data asset a results folder belongs to.

    It is the name of the results folder itself (the runner layout ``<output>/<asset>``).
    A results folder named ``contraqctor_qc`` is one kept inside a raw data asset (the
    layout older versions always wrote): its asset is the folder holding it, except in
    the rig layout ``<asset>/behavior/Logs/contraqctor_qc`` (names matched
    case-insensitively), where it is the folder above ``behavior``.

    Args:
        root: The results folder.

    Returns:
        The asset name.
    """
    if root.name != RESULTS_FOLDER:
        return root.name
    parent = root.parent
    grandparent = parent.parent
    if parent.name.lower() == "logs" and grandparent.name.lower() == "behavior" and grandparent.parent.name:
        return grandparent.parent.name
    return parent.name


def _default_location(asset_name: str, root: t.Any) -> str:
    """Return the default location of a results folder, relative to the root holding the assets.

    Args:
        asset_name: The asset name.
        root: The results folder.

    Returns:
        ``"{asset_name}"``, or ``"{asset_name}/contraqctor_qc"`` for a results folder named
        ``contraqctor_qc``.
    """
    if root.name == RESULTS_FOLDER:
        return f"{asset_name}/{RESULTS_FOLDER}"
    return asset_name


def build_cache(
    folders: Iterable[t.Any],
    cache_dir: t.Any,
    *,
    session_id: t.Optional[Callable[[ResultsFile, str], str]] = None,
    location: t.Optional[Callable[[str, Path], str]] = None,
) -> None:
    """Add the results of many results folders to a cache as one new part per table.

    The asset name of a results folder is its own name, as in the runner layout
    ``<output>/<asset>/results.json``. A results folder named ``contraqctor_qc`` (kept
    inside a raw data asset, the layout older versions wrote) takes the name of the folder
    holding it instead; in the rig layout ``<asset>/behavior/Logs/contraqctor_qc`` it is
    the name of the folder above ``behavior``. By default the session id is the asset
    name, so every run of an asset, with or without session metadata, has the same session
    id, and the location is the path of the results folder relative to the root that holds
    the assets: ``"{asset_name}"``, or ``"{asset_name}/contraqctor_qc"`` for a folder named
    ``contraqctor_qc``.

    Args:
        folders: Results folders, or folders holding ``contraqctor_qc/results.json``.
        cache_dir: The cache folder: a ``str``, ``os.PathLike`` or pathlib-like object.
        session_id: Gives the session id from the results and the asset name.
            Defaults to the asset name.
        location: Gives the location from the asset name and the results folder.
            Defaults to ``"{asset_name}"`` (``"{asset_name}/contraqctor_qc"`` for a folder
            named ``contraqctor_qc``).

    Raises:
        ImportError: If pyarrow is not installed.
        FileNotFoundError: If a folder holds no ``results.json``.
    """
    entries = []
    for folder in folders:
        root = _results_root(folder)
        results = read_results(root)
        asset_name = _asset_name(root)
        sid = session_id(results, asset_name) if session_id is not None else asset_name
        where = location(asset_name, root) if location is not None else _default_location(asset_name, root)
        entries.append((results, sid, asset_name, where))
    append_to_cache(cache_dir, entries)
