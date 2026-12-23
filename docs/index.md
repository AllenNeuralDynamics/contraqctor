---
hide:
  - navigation
---

<div class="cqc-hero" markdown>

# contraqctor<span class="cqc-slash">/</span>

<p class="lead">Describe the data an acquisition writes as a typed contract, load it on demand, and check it with quality control suites whose results become reports, Parquet caches and AIND's quality_control.json.</p>

[Usage](usage.md){ .md-button .md-button--primary }
[API Reference](api/index.md){ .md-button }
[GitHub](https://github.com/AllenNeuralDynamics/contraqctor){ .md-button }

</div>

contraqctor describes and checks the data an acquisition writes. You declare a data contract as Python classes: a
`Dataset` made of `Collection`s, each holding the files a session produces (CSV, JSON, text, Harp device registers,
camera videos and their metadata), with the path where each one is expected. Attribute access is typed, so
`ds.behavior.position.data` is a pandas DataFrame.

Opening a session folder with the contract loads streams on demand. `load_all()` loads every stream and
`collect_errors()` lists the ones that are missing or failed to load. Streams marked `optional` may be absent without
being an error. The session, rig and task files can go in a `Metadata` slot, and `ContractVersions` picks the contract
that matches the version recorded in the session.

Quality control is written as suites: classes whose `test_*` methods return a pass, fail, warning or skip, with
optional metrics, tables and figures. A `Runner` runs the suites, groups their results and prints them. The results can
be written to a results folder (`results.json` and an `assets/` folder), rendered as an HTML report, collected across
sessions into a Parquet cache, and exported to AIND's `quality_control.json`. Ready-made suites check Harp devices, CSV
files and cameras.

The `contraqctor.repair` module fixes known problems in raw data before analysis, such as corrupted camera
`ReferenceTime` values.

```bash
uv add contraqctor   # or: pip install contraqctor
```

## Example

```python
import contraqctor.qc as qc
from contraqctor.contract import Collection, Dataset, optional
from contraqctor.contract.csv import Csv
from contraqctor.contract.text import Text
from contraqctor.qc.results import render_report, write_results


class Behavior(Collection):
    position = Csv("position.csv", index="timestamp")
    notes = optional(Text("notes.txt"))


class Session(Dataset):
    version = "1.0.0"
    behavior = Behavior("behavior")


class PositionQc(qc.Suite):
    def __init__(self, position: Csv):
        self.position = position

    def test_columns(self):
        missing = {"x", "y"} - set(self.position.data.columns)
        if missing:
            return self.fail_test(None, f"Missing columns: {sorted(missing)}")
        return self.pass_test(None, "x and y present", metrics={"samples": len(self.position.data)})


ds = Session("path/to/session")
ds.load_all()
print(ds.collect_errors())

runner = qc.Runner()
runner.add_suite(PositionQc(ds.behavior.position), "Behavior")
results = runner.run_all_with_progress()

folder = write_results(results, "qc_output/session", dataset=ds)
render_report(folder, "qc_output/session/report.html")
```

<div class="grid cards" markdown>

-   **[Usage](usage.md)**: contracts, QC suites and their results, step by step.
-   **[Migration to 0.7](migration-0.7.md)**: updating contracts written for earlier versions.
-   **[API Reference](api/index.md)**: the contract, qc and repair modules.
-   **[Examples](doc_examples/contract.md)**: complete scripts from the examples folder.

</div>
