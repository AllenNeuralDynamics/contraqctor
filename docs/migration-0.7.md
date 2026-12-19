# Migrating to 0.7

Contracts are now declared as classes. Each stream is a class attribute, its name defaults to the attribute name,
and the type checker knows what every attribute is. There are no compatibility shims for the old API.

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
