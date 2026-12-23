"""Type-level tests for the contract API, checked by pyright (not collected by pytest)."""

from typing import Any

import pandas as pd
import pydantic
from typing_extensions import assert_type

from contraqctor.contract import Collection, Dataset, DataStream, Paths, alias, deprecated_alias, optional
from contraqctor.contract.camera import Camera, CameraData
from contraqctor.contract.csv import Csv
from contraqctor.contract.harp import HarpDevice, HarpRegister, SchemaDeviceModule
from contraqctor.contract.json import Json, PydanticModel, SoftwareEvents
from contraqctor.contract.mux import MapFromPaths
from contraqctor.contract.text import Text

from . import fake_device


class Rig(pydantic.BaseModel):
    """Fake rig model."""

    fps: float


class Inner(Collection):
    """Inner collection."""

    rig = PydanticModel("rig.json", model=Rig)
    events = SoftwareEvents("e.json")
    table = Csv("t.csv")
    log = Text("l.txt")
    blob = Json("b.json")
    dev = HarpDevice("d.harp")
    typed_dev = HarpDevice("t.harp", module=fake_device)
    opt_wrapped = optional(HarpDevice("o.harp", module=fake_device))
    opt_csv = optional(Csv("o.csv"))
    renamed = Csv(Paths("new.csv", "old.csv"))
    same_table = alias(table)
    old_table = deprecated_alias(table)


class Root(Dataset):
    """Root dataset."""

    inner = Inner("inner")
    cams = MapFromPaths("videos", factory=Camera)


ds = Root("root")
assert_type(ds.inner, Inner)
assert_type(ds.inner.rig.data, Rig)
assert_type(ds.inner.rig.data.fps, float)
assert_type(ds.inner.events.data, pd.DataFrame)
assert_type(ds.inner.table.data, pd.DataFrame)
assert_type(ds.inner.log.data, str)
assert_type(ds.inner.blob.data, dict[str, Any])
assert_type(ds.inner.dev, HarpDevice[SchemaDeviceModule])
assert_type(ds.inner.dev["X"], HarpRegister)
assert_type(ds.inner.dev["X"].data, pd.DataFrame)
assert_type(ds.inner.typed_dev.device_module.AnalogData, type[fake_device.AnalogData])
assert_type(ds.inner.dev.analog_data, HarpRegister)
assert_type(ds.inner.opt_csv, Csv)  # optional is a tag, not None
assert_type(ds.inner.opt_csv.is_absent, bool)
assert_type(ds.inner.opt_wrapped.device_module.AnalogData, type[fake_device.AnalogData])
assert_type(ds.inner.renamed, Csv)
assert_type(ds.inner.same_table, Csv)
assert_type(ds.cams, MapFromPaths[Camera])
assert_type(ds.cams["face"], Camera)
assert_type(ds.cams.face_camera, Camera)
assert_type(ds.cams["face"].data, CameraData)
for cam in ds.cams:
    assert_type(cam, Camera)
assert_type(ds["inner"], DataStream[Any])

ds.inner.nope  # pyright: ignore[reportAttributeAccessIssue]
ds.inner.typed_dev.device_module.NotARegister  # pyright: ignore[reportAttributeAccessIssue]
ds.inner.old_table  # pyright: ignore[reportDeprecated]
Csv(("a.csv", "b.csv"))  # pyright: ignore[reportArgumentType]
Csv("x.csv", ";")  # pyright: ignore[reportCallIssue]
Csv("x.csv", delimitr=";")  # pyright: ignore[reportCallIssue]
PydanticModel("x.json")  # pyright: ignore[reportCallIssue]
Inner("x", table=Csv("y"))  # pyright: ignore[reportCallIssue]
