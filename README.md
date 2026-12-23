[![contraqctor](./assets/logo-letter.svg)](https://allenneuraldynamics.github.io/contraqctor/)

[![contraqctor](https://tinyurl.com/zf46ufwa)](https://allenneuraldynamics.github.io/contraqctor/)
![CI](https://github.com/AllenNeuralDynamics/contraqctor/actions/workflows/contraqctor.yml/badge.svg)
[![PyPI - Version](https://img.shields.io/pypi/v/contraqctor)](https://pypi.org/project/contraqctor/)
[![License](https://img.shields.io/badge/license-MIT-brightgreen)](LICENSE)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

# contraqctor

A library for managing data contracts and quality control in behavioral datasets.

> ⚠️ **Caution:**  
> This repository is currently under active development and is subject to frequent changes. Features and APIs may evolve without prior notice.

## Installing and Upgrading

If you choose to clone the repository, you can install the package by running the following command from the root directory of the repository:

```bash
pip install .
```

Otherwise, you can use pip:

```bash
pip install contraqctor
```

## Getting started and API usage

The library provides two main functionalities: data contracts for standardized data loading and quality control tools for data validation.

### Creating and Using Data Contracts

Data contracts provide a standard way to access and load data from various sources. Here's a simple example:

```python
from contraqctor.contract import Collection, Dataset, optional
from contraqctor.contract.csv import Csv
from contraqctor.contract.text import Text


class Behavior(Collection):
    """Behavior data."""

    position = Csv("position.csv", description="Animal position data", index="timestamp")
    log = Text("session.log", description="Session log file")
    notes = optional(Text("notes.txt"))  # may be missing; never None


class MyDataset(Dataset):
    """Example dataset."""

    version = "1.0.0"
    behavior = Behavior("behavior")


my_dataset = MyDataset("path/to/dataset")

# Typed access: `position` is a Csv, `.data` is a pandas DataFrame
position_data = my_dataset.behavior.position.data
print(f"Position data shape: {position_data.shape}")

# Untyped lookup by name still works
my_dataset["behavior"]["position"].load()

# Optional streams are never None: ask whether they exist
if my_dataset.behavior.notes.exists():
    print(my_dataset.behavior.notes.data)

# Load all streams and handle errors
my_dataset.load_all()
errors = my_dataset.collect_errors()

# Show the contract as a tree
from contraqctor.contract import print_contract
print_contract(my_dataset)
```

Session, rig and task files go in a `Metadata` slot, and `ContractVersions` opens a session with the contract
that fits the version in its task-logic file:

```python
from aind_behavior_services import Rig, Session, Task

from contraqctor.contract import ContractVersions, Metadata, VersionRange


class MyDatasetV1(Dataset):
    version = "1.0.0"
    # `session_output.json`, else `session_input.json`; same for the rig and the task logic
    metadata = Metadata("behavior/Logs", session=Session, rig=Rig, task=Task)
    behavior = Behavior("behavior")


versions = ContractVersions(VersionRange(">=1.0,<2", MyDatasetV1))
ds = versions.open("path/to/dataset")
rig = ds.metadata.rig.data  # a Rig
```

Coming from an earlier version? See the [migration guide](https://github.com/AllenNeuralDynamics/contraqctor/blob/main/docs/migration-0.7.md).

### Quality Control of Primary Data

The QC module helps validate your data to ensure it meets specific requirements:

```python
import contraqctor.qc as qc

# Using the dataset created above
data_stream = my_dataset.behavior.position

# Create and run test suites
runner = qc.Runner()

# Add test suites for different data types
runner.add_suite(qc.csv.CsvTestSuite(data_stream))

# Or create your own custom test suite
class MyCustomTestSuite(qc.Suite):
    def __init__(self, data_stream):
        self.data_stream = data_stream
        
    def test_has_expected_columns(self):
        """Check if data has required columns."""
        expected_cols = {"timestamp", "x", "y", "speed"}
        if not expected_cols.issubset(self.data_stream.data.columns):
            missing = expected_cols - set(self.data_stream.data.columns)
            return self.fail_test(None, f"Missing columns: {missing}")
        return self.pass_test(None, "All required columns present")

runner.add_suite(MyCustomTestSuite(data_stream))

# Run all tests and display results
results = runner.run_all_with_progress()
```

For more detailed examples, please check the [Examples](https://github.com/AllenNeuralDynamics/contraqctor/tree/main/examples) folder.

---

## Contributors

Contributions to this repository are welcome! However, please ensure that your code adheres to the recommended DevOps practices below:

### Linting

We use [ruff](https://docs.astral.sh/ruff/) as our primary linting tool.

### Testing

Attempt to add tests when new features are added.
To run the currently available tests, run `uv run pytest` from the root of the repository.

### Lock files

We use [uv](https://docs.astral.sh/uv/) to manage our lock files and therefore encourage everyone to use uv as a package manager as well.