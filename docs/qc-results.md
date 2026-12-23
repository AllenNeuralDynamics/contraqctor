# QC results format

A QC run can be saved as a results folder. The folder can be read back, rendered as an HTML report, collected with other sessions into a Parquet cache, and exported to AIND's `quality_control.json`. The functions are in `contraqctor.qc.results` and `contraqctor.qc.export`.

## Folder layout

A results folder is any folder holding a `results.json` and an `assets/` folder. The writer does not add a folder of its own: the caller chooses the folder. A QC runner that writes the results of many assets to one output folder uses one results folder per asset:

```
<output>/
  <asset>/
    results.json
    assets/
      Behavior.test_event_plot.asset.png
      ...
```

To keep the results inside a raw data asset, write them to `<asset>/contraqctor_qc/`. Older versions of contraqctor always wrote this nested layout; such folders are still read (see [Reading](#reading)).

- `results.json` holds one `ResultsFile`: `format_version` (currently `1`), `created` (UTC), `contraqctor_version`, `contract` (name and version), `session` and `rig` metadata, a `summary` with the number of results per status, and `results`.
- Each entry in `results` records the `group`, `suite`, `test`, the `stream` it checked (`path` and dynamic collection `instance`), the `status` (`passed`, `failed`, `warning`, `skipped` or `error`), the `message` and `description`, scalar `metrics` with optional `metric_specs` (unit, min, max), `tables`, `artifacts`, other JSON `data`, and `error` details.
- `assets/` holds the artifacts the tests produced, such as figures. Each artifact in `results.json` gives its `path` relative to the results folder, its `codec` and its `media_type`.

Each result has a `key`, `"{SuiteClassName}.{test} @ {path}"`. `SuiteClassName` is the suite's short name, the last part of the stored `suite` (for example `EventsQc` for `example.qc.EventsQc`). `path` is the stream path joined by `.`, with `[*]` added for instances of a dynamic collection, for example `CameraQc.test_frame_rate @ cameras[*]`. A result that checks no stream uses its group instead (`ungrouped` when it has none). The key identifies the same check across sessions. It is stored in `results.json` as each result's `key`. On reading, the stored value is ignored and the key is recomputed from the other fields.

`contraqctor.qc.results.json_schema()` returns the JSON Schema of `results.json`.

## Writing

`write_results` takes the output of `Runner.run_all` (or a flat list of results) and the results folder, and returns that folder:

```python
from contraqctor.qc import Runner
from contraqctor.qc.results import write_results

runner = Runner()
runner.add_suite(MySuite(dataset), group="Behavior")
results = runner.run_all()

qc_folder = write_results(results, "qc_output/my_asset", dataset=dataset)
```

`results.json` and `assets/` are written directly into the folder, which is created if needed. Passing `dataset` records the contract, session and rig. An existing `assets` folder is deleted before the new artifacts are written. The folder can also be a pathlib-like object such as a `UPath`.

## Reading

```python
from contraqctor.qc.results import load_artifact, read_results

results = read_results("qc_output/my_asset")
for entry in results.results:
    print(entry.key, entry.status, entry.metrics)

figure = load_artifact("qc_output/my_asset", results.results[0].artifacts[0])
```

`read_results`, `load_artifact` and `artifact_bytes` take the results folder. For folders written in the older nested layout they also accept the folder holding `contraqctor_qc/results.json`, so `read_results("path/to/session")` reads `path/to/session/contraqctor_qc`. `read_results` raises `ValueError` when the file has a `format_version` it does not support.

## HTML report

```python
from contraqctor.qc.results import render_report

render_report("qc_output/my_asset", "report.html", title="Session QC")
```

The report is one self-contained HTML file. A custom `results_report.html` template can be passed with `template_dir`.

### Breaking changes

- The old `report.html` template was removed; reports, including those of `HtmlReporter`, are rendered from `results_report.html`. A `template_dir` that holds only a custom `report.html` now raises `FileNotFoundError`. Rename and adapt the template to `results_report.html`.
- `HtmlReporter`'s `serializer=` argument is deprecated and ignored. Artifacts are encoded by codecs; passing it emits a `DeprecationWarning`.

## Parquet cache

The cache collects the results of many sessions into Parquet tables. It needs pyarrow:

```
pip install contraqctor[cache]
```

```python
from contraqctor.qc.results import build_cache, compact_cache, read_manifest

build_cache(["qc_output/s1", "qc_output/s2"], "qc_cache")
compact_cache("qc_cache")  # optional: merge parts, keep the latest run of each session
manifest = read_manifest("qc_cache")
```

The cache folder holds a `manifest.json` and one folder per table with Parquet part files. The manifest has `format_version`, `updated`, `tables`, which lists the part files of each table relative to the cache folder, and `retired`. Read only the parts the manifest lists. `append_to_cache` adds parts and `compact_cache` merges them, and both write the parts before the manifest. Anything that copies or uploads a cache, for example to S3, must likewise sync the part files before `manifest.json`.

`compact_cache` does not delete the parts it replaces right away, so a reader that loaded the previous manifest can still read them. It lists them under `retired` as `{"path": ..., "retired": <ISO 8601 UTC time>}`. A later `compact_cache` call deletes the parts that have been retired for at least `retire_after` (default 24 hours).

`build_cache` takes results folders (or, for the older layout, folders holding `contraqctor_qc/results.json`). The asset name is the name of the results folder, as in `<output>/<asset>/results.json`. A results folder named `contraqctor_qc` is one kept inside a raw data asset, so its asset name is the name of the folder holding it; in the rig layout `<asset>/behavior/Logs/contraqctor_qc` it is the folder above `behavior` (`behavior` and `Logs` are matched case-insensitively). By default:

- The session id is the asset name, so a run without session metadata (for example one that errored early) and a later successful run of the same asset have the same session id, and compaction keeps only the later one. Pass `session_id=lambda results, asset_name: ...` to choose another id.
- The location is the path of the results folder relative to the root that holds the assets: `"{asset_name}"` for `<output>/<asset>/`, and `"{asset_name}/contraqctor_qc"` for a results folder named `contraqctor_qc`. A browser builds the URL of a results folder from that root plus `location`. Pass `location=lambda asset_name, folder: ...` to store something else, such as a full URL; `folder` is the results folder.

A run is identified by `run_id = "{session_id}@{created}"`, where `created` is written exactly as in `results.json` (UTC, ending in `Z`). `session_date` is null when the session date has no timezone offset. `experimenter` is a list of strings from the session's `experimenter` (a list of names or a single name); it is null, never an empty list, when the session names no experimenter. Parts written before `experimenter` was added lack the column: compaction reads it as null, and a reader of several parts should read them by column name (for example DuckDB's `read_parquet(..., union_by_name = true)`).

| Table | Columns |
| --- | --- |
| `sessions` | `run_id`, `session_id`, `asset_name`, `location`, `created`, `contract_name`, `contract_version`, `contraqctor_version`, `passed`, `failed`, `warning`, `skipped`, `error`, `subject_id`, `session_name`, `session_date`, `rig_name`, `computer_name`, `experimenter` |
| `results` | `run_id`, `session_id`, `key`, `group`, `suite`, `test`, `stream_path`, `instance`, `status`, `message`, `artifact_count` |
| `metrics` | `run_id`, `session_id`, `key`, `instance`, `name`, `value`, `unit`, `min`, `max` |

For example, to load the metrics table with pandas:

```python
import pandas as pd

parts = [f"qc_cache/{part}" for part in read_manifest("qc_cache")["tables"]["metrics"]]
metrics = pd.concat(pd.read_parquet(part) for part in parts)
```

## AIND quality_control.json

`contraqctor.qc.export` converts a `ResultsFile` to AIND's `quality_control.json` (aind-data-schema 2.x, schema version `2.4.2`). contraqctor does not depend on aind-data-schema. The caller passes the modality as a dict.

```python
from contraqctor.qc.export import write_quality_control
from contraqctor.qc.results import read_results

write_quality_control(
    read_results("qc_output/my_asset"),
    "qc_output/my_asset/quality_control.json",
    modality={"name": "Behavior", "abbreviation": "behavior"},
)
```

The mapping is:

- Each result that is not skipped becomes one metric. Its `name` is the result key. For dynamic collection instances, `[*]` is replaced by the instance names, for example `[FaceCamera]`.
- `value` is the result's `metrics`, or `{"status": <status>}` when the result has none.
- `passed` and `warning` map to `Pass`, and `failed` and `error` map to `Fail`. Warnings also get the tag `contraqctor_status: warning`.
- Tags carry `group` and `suite`. A result with no group is tagged `group: "ungrouped"`. `default_grouping` is `["group"]`.
- `reference` is the path of the first artifact. `stage` is `Raw data`. Every status has `evaluator` (default `contraqctor`) and `timestamp` set to the time the results were written.

To validate the output against aind-data-schema without adding it to your environment:

```
uv run --with "aind-data-schema>=2.9,<3" python -c "import json; from aind_data_schema.core.quality_control import QualityControl; QualityControl.model_validate(json.load(open('quality_control.json'))); print('ok')"
```

contraqctor's own test of this export validates the output against aind-data-schema. aind-data-schema is not a dependency of contraqctor, so the test is skipped in a normal run. To run it on demand:

```
uv run --with "aind-data-schema>=2.9,<3" pytest tests/test_qc/test_export_aind.py --no-cov
```

`--no-cov` turns off the project's coverage threshold, which a single test file does not reach.
