# Usage

Run QC on a dataset, save the results, and do something with them. The functions are in `contraqctor.qc.results` and `contraqctor.qc.export`.

## Run and save

```python
from contraqctor.qc import Runner
from contraqctor.qc.results import write_results

runner = Runner()
runner.add_suite(MySuite(dataset), group="Behavior")
results = runner.run_all()

folder = write_results(results, "qc_output/my_asset", dataset=dataset)
```

This writes `results.json` and an `assets/` folder (figures and other artifacts) into `qc_output/my_asset`. Passing `dataset` records the contract, session and rig.

## Figures

Build figures with `matplotlib.figure.Figure`, never `matplotlib.pyplot`. A `Figure` made directly is not tracked by pyplot, so saving it opens no window and leaks no memory. QC runs unattended, on rig PCs and servers.

```python
from matplotlib.figure import Figure

fig = Figure(figsize=(8, 4))
ax = fig.subplots()
ax.plot(t, signal)
return self.pass_test(metrics, context=ContextExportableObj.as_context(fig))
```

## Read

```python
from contraqctor.qc.results import load_artifact, read_results

results = read_results("qc_output/my_asset")
for entry in results.results:
    print(entry.key, entry.status, entry.metrics)

figure = load_artifact("qc_output/my_asset", results.results[0].artifacts[0])
```

Each result has a stable `key`, such as `CameraQc.test_frame_rate @ cameras[*]`, that identifies the same check across sessions. `contraqctor.qc.results.json_schema()` returns the schema of `results.json`.

## HTML report

```python
from contraqctor.qc.results import render_report

render_report("qc_output/my_asset", "report.html", title="Session QC")
```

## Collect many sessions

Requires `pip install contraqctor[cache]`.

```python
import pandas as pd
from contraqctor.qc.results import build_cache, compact_cache, read_manifest

build_cache(["qc_output/s1", "qc_output/s2"], "qc_cache")
compact_cache("qc_cache")  # optional: merge parts, keep the latest run of each session

parts = read_manifest("qc_cache")["tables"]["metrics"]
metrics = pd.concat(pd.read_parquet(f"qc_cache/{part}") for part in parts)
```

The cache has three tables: `sessions`, `results` and `metrics`. Read only the parts listed in `manifest.json`, and when copying a cache, copy the parts before the manifest.

## Export to AIND

```python
from contraqctor.qc.export import write_quality_control
from contraqctor.qc.results import read_results

write_quality_control(
    read_results("qc_output/my_asset"),
    "qc_output/quality_control.json",
    modality={"name": "Behavior", "abbreviation": "behavior"},
    results_folder="qc_output/my_asset",
    allow_failures=True,
)
```

Each result that was not skipped becomes one AIND metric named by its key; `passed` and `warning` map to `Pass`, `failed` and `error` to `Fail`. aind-data-schema is not a dependency.

A metric's `reference` is its first figure. Pass `results_folder` so the reference points at the figure inside the results folder, relative to `quality_control.json` (here `my_asset/assets/<file>.png`); nothing is copied. `allow_failures=True` tags every metric `qc_policy: allow_failure` and lists that tag in `allow_tag_failures`, so failing metrics are reported without failing the asset's overall QC.
