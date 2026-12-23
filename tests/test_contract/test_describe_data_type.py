"""Tests for ``describe()["data_type"]`` on parameterised subclasses."""

from contraqctor.contract.harp import HarpDevice
from contraqctor.contract.json import SoftwareEvents
from contraqctor.contract.mux import MapFromPaths


def _data_type(stream):
    return stream.describe()["data_type"]


def test_software_events_reports_dataframe():
    assert _data_type(SoftwareEvents("e.json")) == "pandas.DataFrame"


def test_dynamic_collections_report_list():
    assert _data_type(MapFromPaths(factory=SoftwareEvents)) == "builtins.list"
    assert _data_type(HarpDevice("x.harp")) == _data_type(MapFromPaths(factory=SoftwareEvents))
