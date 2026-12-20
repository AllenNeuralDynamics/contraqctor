"""A Parquet cache of the QC results of many sessions.

The cache is a folder holding one sub-folder per table (``sessions``, ``results`` and
``metrics``) of Parquet part files, and a ``manifest.json`` listing the parts of each
table, relative to the cache folder and ``/``-separated. Parts are appended by
:func:`append_to_cache` and merged by :func:`compact_cache`; both write the parts
before the manifest, so a reader that follows the manifest never sees a missing part.

Paths may be ``str``, ``os.PathLike`` or any pathlib-like object (for example an
fsspec-backed ``UPath``); only ``/``, ``mkdir``, ``exists``, ``read_text``,
``write_text``, ``read_bytes``, ``write_bytes`` and ``unlink`` are used on them.

Writing and compacting need ``pyarrow`` (the ``contraqctor[cache]`` extra);
:func:`cache_rows` and :func:`read_manifest` do not.
"""

import datetime
import json
import secrets
import typing as t
from collections.abc import Iterable

from ._model import ResultEntry, ResultsFile
from ._reader import _results_root, read_results
from ._writer import _as_path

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
TABLES = ("sessions", "results", "metrics")

_STRING, _INT32, _FLOAT64, _TIMESTAMP = "string", "int32", "float64", "timestamp"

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
    }
    return pa.schema([pa.field(name, types[kind]) for name, kind in _COLUMNS[table]])


def _text(value: t.Any) -> t.Optional[str]:
    """Return ``value`` as a string, or None when it is None."""
    return None if value is None else str(value)


def _timestamp(value: t.Any) -> t.Optional[datetime.datetime]:
    """Parse a timestamp, assuming UTC when it has no timezone.

    Args:
        value: A datetime, an ISO 8601 string, or anything else.

    Returns:
        The timestamp in UTC, or None if ``value`` is not a datetime or a parsable string.
    """
    if isinstance(value, str):
        try:
            value = datetime.datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime.datetime):
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=datetime.timezone.utc)
    return value.astimezone(datetime.timezone.utc)


def _metric_value(value: t.Any) -> t.Optional[float]:
    """Return a metric value as a float: bools become 0/1 and None stays None."""
    return None if value is None else float(value)


def _instance(entry: ResultEntry) -> str:
    """Return the ``/``-joined instance keys of a result, empty when it has none."""
    return "/".join(entry.stream.instance) if entry.stream is not None else ""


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
    """
    run_id = f"{session_id}@{results.created.isoformat()}"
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
        relative to the cache folder) and ``updated`` (ISO 8601 UTC string, None for a
        new cache), plus any other keys found in the file.

    Raises:
        ValueError: If the manifest has an unknown ``format_version``.
    """
    path = _as_path(cache_dir) / MANIFEST_FILE
    if not path.exists():
        return {"format_version": CACHE_FORMAT_VERSION, "tables": {table: [] for table in TABLES}, "updated": None}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    version = manifest.get("format_version")
    if version != CACHE_FORMAT_VERSION:
        raise ValueError(f"Unsupported cache format_version {version!r}; expected {CACHE_FORMAT_VERSION}.")
    tables = manifest.setdefault("tables", {})
    for table in TABLES:
        tables.setdefault(table, [])
    manifest.setdefault("updated", None)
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
    """Write a Parquet part of a table.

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
    pq.write_table(table, buffer)
    folder = root / table_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.parquet").write_bytes(buffer.getvalue().to_pybytes())
    return f"{table_name}/{stem}.parquet"


def _read_part(root: t.Any, relative: str, schema: t.Any) -> t.Any:
    """Read a Parquet part of a table, cast to the table schema.

    Args:
        root: The cache folder.
        relative: The part path relative to the cache folder.
        schema: The table schema.

    Returns:
        The pyarrow table.
    """
    pa, pq, _ = _pyarrow()
    data = _resolve(root, relative).read_bytes()
    return pq.read_table(pa.BufferReader(data)).select(schema.names).cast(schema)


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


def compact_cache(cache_dir: t.Any) -> None:
    """Merge the parts of each table into one, keeping only the latest run of each session.

    The latest run of a session is the one with the greatest ``created``; a run found in
    several parts is kept from the first of them only. The merged parts are written
    first, then the manifest is rewritten to list only them, then the old parts are deleted.

    Args:
        cache_dir: The cache folder: a ``str``, ``os.PathLike`` or pathlib-like object.

    Raises:
        ImportError: If pyarrow is not installed.
        ValueError: If the manifest has an unknown ``format_version``.
    """
    pa, _, pc = _pyarrow()
    root = _as_path(cache_dir)
    manifest = read_manifest(root)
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
    _write_manifest(root, manifest)
    for table in TABLES:
        for part in old_parts[table]:
            if part == new_parts[table]:
                continue
            path = _resolve(root, part)
            if path.exists():
                path.unlink()


def build_cache(folders: Iterable[t.Any], cache_dir: t.Any) -> None:
    """Add the results of many ``contraqctor_qc`` folders to a cache as one new part per table.

    The asset name of a folder is the name of its parent; the session id is the
    ``session_name`` of the session metadata, or the asset name when there is none; the
    location is the ``contraqctor_qc`` folder path as a string.

    Args:
        folders: ``contraqctor_qc`` folders or their parents.
        cache_dir: The cache folder: a ``str``, ``os.PathLike`` or pathlib-like object.

    Raises:
        ImportError: If pyarrow is not installed.
        FileNotFoundError: If a folder holds no ``results.json``.
    """
    entries = []
    for folder in folders:
        root = _results_root(folder)
        results = read_results(root)
        asset_name = root.parent.name
        session_name = (results.session or {}).get("session_name")
        session_id = str(session_name) if session_name else asset_name
        entries.append((results, session_id, asset_name, str(root)))
    append_to_cache(cache_dir, entries)
