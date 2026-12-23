# Migrating to 0.7

Contracts are now declared as classes. Each stream is a class attribute, its name defaults to the attribute name,
and the type checker knows what every attribute is.

!!! warning "0.7 removes the old contract API"
    Contracts written for 0.6 and earlier do not run on 0.7: `DataStreamCollection`, `reader_params` and the other
    old names are gone, and there is no compatibility layer. Convert your contracts with this guide before upgrading,
    or pin `contraqctor<0.7` until you do.

## Before and after

Before, a contract was built by calling constructors with `reader_params`:

```python
from pathlib import Path

from contraqctor.contract import Dataset, DataStreamCollection
from contraqctor.contract.csv import Csv
from contraqctor.contract.harp import HarpDevice
from contraqctor.contract.text import Text

root = Path("session")
ds = Dataset(
    name="my_dataset",
    version="1.0.0",
    data_streams=[
        DataStreamCollection(
            name="Behavior",
            data_streams=[
                HarpDevice(name="HarpBehavior", reader_params=HarpDevice.make_params(path=root / "behavior/Behavior.harp")),
                Csv("Position", reader_params=Csv.make_params(path=root / "behavior/position.csv", index="t")),
                Text(name="Log", reader_params=Text.make_params(path=root / "behavior/session.log")),
            ],
        ),
    ],
)
position = ds["Behavior"]["Position"].data
```

Now, the contract is a class and the root is given when it is instantiated. Relative paths are resolved against
the parent:

```python
from contraqctor.contract import Collection, Dataset, optional
from contraqctor.contract.csv import Csv
from contraqctor.contract.harp import HarpDevice
from contraqctor.contract.text import Text


class Behavior(Collection):
    harp_behavior = HarpDevice("Behavior.harp")
    position = Csv("position.csv", index="t")
    log = optional(Text("session.log"))


class MyDataset(Dataset):
    version = "1.0.0"
    behavior = Behavior("behavior")


ds = MyDataset("session")
position = ds.behavior.position.data  # a pandas DataFrame, known to the type checker
```

## What changed

| Before | After |
|---|---|
| `Csv("n", reader_params=Csv.make_params(path=p, index="t"))` | `n = Csv("rel/path.csv", index="t")` in a class body |
| `Dataset(name, version=v, data_streams=[...])` | `class X(Dataset): version = v` |
| `DataStreamCollection(name, data_streams=[...])` | `class X(Collection)` |
| `dataset["Behavior"]["HarpBehavior"]` | `dataset.behavior.harp_behavior` (string lookup still works, snake_case) |
| `device["AnalogData"]` | unchanged; also `device.analog_data` |
| `stream.reader_params.x` | `stream.x` |
| `collection.iter_all()` | `collection.walk()` |
| `collection.at("x")`, `collection.at.x` | `collection.x` or `collection["x"]` |
| `MapFromPaths(name, reader_params=MapFromPaths.make_params(paths=[d], include_glob_pattern=[g], inner_data_stream=T, inner_param_factory=f))` | `MapFromPaths("d", factory=T, include=[g])` |
| custom stream: `__init__` + `*Params` dataclass + `_reader` function | `class X(Reader[T])` with annotated settings and `_read(self)` |
| stream that may be missing | `optional(T(...))`; check `stream.exists()` or `stream.is_absent` (never `None`) |
| file renamed on disk | `T(Paths("New.ext", "Old.ext"))` |
| attribute renamed in the contract | `old = deprecated_alias(new)` |
| `print_data_stream_tree(ds)` / `print_data_stream_tree_html(ds)` | `print_contract(ds)` / `to_html(ds.describe())`, or just display `ds` in Jupyter |
| `collection["FaceCamera"]` on a `MapFromPaths` | still works; also `collection.face_camera` |
| `HarpDevice` `epoch` setting | removed |
| `MessageType` column in Harp data | `message_type` (values `'Read'`, `'Write'`, `'Event'`) |
| a hand-written collection of `*_input.json` files | `Metadata(...)`, see [Metadata](#metadata) |
| `.metadata` on the rich tree object | removed; the metadata is drawn as the dataset's first child |

## Harp data

Harp registers are read with `harp.data`, so the frames follow its conventions:

- The `MessageType` column is now `message_type`. Its values are `'Read'`, `'Write'` and `'Event'`.
- Payload columns are snake_case.
- Bit-mask registers are no longer expanded into one column per flag. They come as a single integer `value`
  column, and flags are read with bitwise operators.

```python
events = device.lick_state.data
events = events[events["message_type"] == "Event"]
lick0 = (events["value"] & 0b01) != 0
```

To get one boolean column per flag, set `demux_bit_masks` on the device (or on one register). The columns
are named after the enum members, so `DIPort0` becomes `DI_PORT0`:

```python
class Behavior(Collection):
    harp_behavior = HarpDevice("Behavior.harp", demux_bit_masks=True)
    # or only for one register, after the device is built:
    # ds.behavior.harp_behavior.lick_state.demux_bit_masks = True
```

## Optional streams with children

`optional(stream)` only makes the stream itself optional. Children that exist only after loading, such as Harp
registers or `MapFromPaths` children, still raise if they are missing. Use `include_children=True` to make the
stream and every descendant optional:

```python
sniff = optional(HarpDevice("SniffDetector.harp"), include_children=True)
```

A missing descendant is absent, not an error, in `load`, `walk`, `collect_errors`, `describe` and the QC
suites. `describe()` lists them under `optional_children`.

## Names and paths

Attribute names come from the stream name in snake_case, and a digit followed by a capital letter starts a new
word: `IOPort2State` becomes `io_port2_state`, `DIPort0` becomes `di_port0`.

Paths are resolved by trying the exact path first and then one case-insensitive match per path component. This
makes `EndSession.json` match `endsession.json` on case-sensitive file systems and on S3. A case-insensitive
match logs one warning per declared and actual pair. If several files match, `AmbiguousPathError` is raised.
The Harp `device.yml` and the camera `metadata.csv` and video files use the same lookup. A Harp register's
`resolved_path` is its own `.bin` file, and a missing device folder is one load error instead of one per
register.

## Metadata

The session, rig and task files have their own slot on the dataset. This replaces collections of
`PydanticModel("rig_input.json", ...)` streams written by hand.

```python
from aind_behavior_services import Rig, Session, Task

from contraqctor.contract import Dataset, Metadata


class MyDataset(Dataset):
    version = "1.0.0"
    metadata = Metadata("behavior/Logs", session=Session, rig=Rig, task=Task)


ds = MyDataset("session")
ds.metadata.rig.data  # a Rig
ds.metadata.rig.json  # the raw dict, available even if validation failed
```

- `BaseMetadata` owns the defaults: `session_output.json`, `rig_output.json` and `tasklogic_output.json`, each
  falling back to the `*_input.json` file. Pass `session_path=`, `rig_path=` or `task_path=` to change any of
  them. The task file is always optional.
- `Metadata[TSession, TRig, TTask]` validates the files with the given models, so `.data` is typed.
- `JsonMetadata` only reads the files, and `.data` is the dict. Use it for contracts that predate the models.
- A dataset declares at most one metadata child.
- `describe()` reports it under `describe()["metadata"]`, not in `children`.

## Versions

`ContractVersions` picks the dataset class that fits a session. Build it from `VersionRange` values. The type
checker infers the union of their classes as the result of `open`.

```python
from contraqctor.contract import ContractVersions, VersionRange

versions = ContractVersions(
    VersionRange(">=0.6,<0.7", V06Dataset),
    VersionRange("<0.4", LegacyDataset, best_effort="loaded with the v0.4 contract"),
    prerelease="warn",  # or "accept" / "error"
)
ds = versions.open("session")  # V06Dataset | LegacyDataset
```

- Overlapping ranges raise when the registry is built, so the order of the ranges does not matter.
- The version is read from the task-logic file only (`version`, else `schema_version`). If the candidate files
  disagree, a warning is logged. Use `infer_version(root)` to see what was found, or `open(root, version=...)` to
  set it.
- With no version, `default=` is used, or else the latest range with a warning.
- `resolve(version)` returns the class, `describe(version)` describes it without a dataset, and `latest` is the
  class with the highest range.
- A range with `best_effort=` logs a warning when used. The message is stored in `Dataset.best_effort` and
  reported by `describe()`.
- `prerelease` sets what happens with a version such as `1.0.0-rc.1`. Matching ignores the suffix.

## Renders

- `to_html` draws a collapsible tree with one line per stream: name, type, file and tags. Collections start
  open. Hovering a line shows its description, and opening a stream shows the Python expression that reaches it
  (`ds.behavior.harp_behavior`), its path, fallbacks, reader and settings.
- The metadata is drawn as the dataset's first child (`ds.metadata`), in both the HTML and the terminal tree. A
  metadata file is labelled by its model (`Session`).
- The rich tree has no `.metadata` attribute anymore.
- A contract class renders without state, which is what a docs build sees. A loaded dataset adds error and
  absent tags.
- `describe()` reports the `attribute` of each child.

## Custom streams

A stream declares its settings as annotated class attributes and implements `_read`. The generated constructor
takes the path first and the settings as keywords:

```python
import numpy as np
import tifffile

from contraqctor.contract import Reader, local_file


class Tiff(Reader[np.ndarray]):
    dtype: str = "uint16"  # a setting

    def _read(self) -> np.ndarray:
        with local_file(self.resolved_path) as p:
            return tifffile.imread(p).astype(self.dtype)


stack = Tiff("stack.tif", dtype="uint8")
```

## QC reports

- Reports, including those of `HtmlReporter`, are rendered from the `results_report.html` template. A `template_dir` holding only a custom `report.html` now raises `FileNotFoundError`; rename and adapt it to `results_report.html`.
- `HtmlReporter`'s `serializer=` argument is ignored and emits a `DeprecationWarning`.
