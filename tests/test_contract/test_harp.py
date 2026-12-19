"""Tests for the harp contract module against an on-disk Harp dataset."""

import re
import struct

import pytest
from harp.device.schema import create_device_module

from contraqctor.contract import harp as harp_contract
from contraqctor.contract.base import optional
from contraqctor.contract.collection import Collection
from contraqctor.contract.harp import (
    DeviceYmlByFile,
    DeviceYmlByRegister0,
    DeviceYmlByUrl,
    DeviceYmlByWhoAmI,
    HarpDevice,
    HarpRegister,
)
from contraqctor.contract.mux import MapFromPaths

DEVICE_YML = """\
%YAML 1.1
---
device: Dev
whoAmI: 1234
firmwareVersion: "1.2"
hardwareTargets: "1.0"
registers:
  LickState:
    address: 32
    type: U8
    access: Event
    maskType: Channels
    description: Lick state bitmask
  RawVoltage:
    address: 34
    type: U16
    access: Event
    description: Raw ADC
  SensorData:
    address: 35
    type: U16
    length: 2
    access: Event
    payloadSpec:
      Temperature: {offset: 0}
      Humidity: {offset: 1}
  Reserved0:
    address: 36
    type: U8
    access: Read
    visibility: private
  NeverLogged:
    address: 37
    type: U8
    access: Read
bitMasks:
  Channels:
    bits:
      Channel0: 0x1
      Channel1: 0x2
"""

_READ, _WRITE, _EVENT = 1, 2, 3
_U8, _U16 = 0x01, 0x02


def _frame(message_type: int, address: int, payload_type: int, fmt: str, values: tuple, seconds: int) -> bytes:
    payload = struct.pack("<" + fmt, *values)
    body = bytes([address, 255, payload_type | 0x10]) + struct.pack("<IH", seconds, 0) + payload
    message = bytes([message_type, len(body) + 1]) + body
    return message + bytes([sum(message) & 0xFF])


@pytest.fixture
def harp_dataset(tmp_path):
    root = tmp_path / "Dev.harp"
    root.mkdir()
    (root / "device.yml").write_text(DEVICE_YML)

    def write(address, payload_type, fmt, rows):
        (root / f"Dev_{address}.bin").write_bytes(
            b"".join(_frame(mt, address, payload_type, fmt, v, s) for mt, v, s in rows)
        )

    write(0, _U16, "H", [(_READ, (1234,), 1)])
    write(32, _U8, "B", [(_EVENT, (1,), 1), (_EVENT, (3,), 2), (_EVENT, (0,), 3)])
    write(34, _U16, "H", [(_EVENT, (100,), 1), (_EVENT, (200,), 2)])
    write(35, _U16, "HH", [(_EVENT, (25, 60), 1), (_EVENT, (26, 61), 2)])
    write(36, _U8, "B", [(_READ, (7,), 1)])
    return root


def _load(root, **kwargs) -> HarpDevice:
    return HarpDevice(root, device_yml_hint=DeviceYmlByFile(), **kwargs).load()


def _module(root):
    return create_device_module((root / "device.yml").read_bytes(), require_converters=False)


class TestHarpDevice:
    def test_registers_and_schema(self, harp_dataset):
        device = _load(harp_dataset)
        names = [r.name for r in device]

        assert {"WhoAmI", "LickState", "RawVoltage", "SensorData"} <= set(names)
        assert "Reserved0" not in names
        assert device.device_schema.whoAmI == 1234
        assert device.device_schema.firmwareVersion == "1.2"
        assert device.dataset_reader.root == harp_dataset
        assert device["LickState"].description == "Lick state bitmask"
        assert device["WhoAmI"].description  # core registers carry their docstring
        assert isinstance(device["RawVoltage"], HarpRegister)
        assert device["RawVoltage"].register_class.address == 34

    def test_dataframe_layout(self, harp_dataset):
        device = _load(harp_dataset)

        who_am_i = device["WhoAmI"].data
        assert list(who_am_i.columns) == ["message_type", "value"]
        assert who_am_i.index.name == "Time"
        assert who_am_i["value"].iloc[-1] == 1234
        assert list(who_am_i["message_type"].astype(str)) == ["Read"]

        sensor = device["SensorData"].data
        assert list(sensor.columns) == ["message_type", "temperature", "humidity"]
        assert list(sensor["temperature"]) == [25, 26]

    def test_bit_masks_not_demuxed_by_default(self, harp_dataset):
        lick = _load(harp_dataset)["LickState"].data
        assert list(lick.columns) == ["message_type", "value"]
        assert list(lick["value"]) == [1, 3, 0]

    def test_bit_masks_demuxed(self, harp_dataset):
        lick = _load(harp_dataset, demux_bit_masks=True)["LickState"].data
        assert list(lick.columns) == ["message_type", "CHANNEL0", "CHANNEL1"]
        assert list(lick["CHANNEL1"]) == [False, True, False]

    def test_register_read_params_override(self, harp_dataset):
        register = _load(harp_dataset)["LickState"]
        assert list(register.data.columns) == ["message_type", "value"]
        register.demux_bit_masks = True
        assert not register.has_data
        assert list(register.data.columns) == ["message_type", "CHANNEL0", "CHANNEL1"]

    def test_private_registers_are_never_exposed(self, harp_dataset):
        names = [r.name for r in _load(harp_dataset)]
        assert not any(name.lstrip("_") == "Reserved0" for name in names)

    def test_exclude_common_registers(self, harp_dataset):
        names = [r.name for r in _load(harp_dataset, include_common_registers=False)]
        assert "WhoAmI" not in names
        assert "LickState" in names

    def test_missing_register_file_is_load_error(self, harp_dataset):
        register = _load(harp_dataset)["NeverLogged"].load()
        assert register.has_error
        assert not register.has_data
        with pytest.raises(FileNotFoundError):
            register.read()

    def test_device_yml_by_register0(self, harp_dataset, monkeypatch):
        seen = []

        def fetch(who_am_i, release):
            seen.append((who_am_i, release))
            return DEVICE_YML.encode()

        monkeypatch.setattr(harp_contract, "_fetch_yml_bytes_from_who_am_i", fetch)
        device = HarpDevice(harp_dataset, device_yml_hint=DeviceYmlByRegister0()).load()
        assert not device.has_error
        assert seen == [(1234, "main")]


def test_module_argument_is_used(harp_dataset):
    mod = _module(harp_dataset)
    dev = HarpDevice(harp_dataset, module=mod)
    assert dev.device_module is mod and dev.dataset_reader.device_module is mod
    assert dev.device_schema.whoAmI == mod.WHO_AM_I


def test_module_without_any_schema_still_loads(harp_dataset):  # Review Focus 5
    mod = _module(harp_dataset)
    (harp_dataset / "device.yml").unlink()
    dev = HarpDevice(harp_dataset, module=mod).load()
    assert not dev.has_error and len(list(dev)) > 0
    with pytest.raises(ValueError, match="schema"):
        dev.device_schema


def test_module_metadata_preferred_over_yml(harp_dataset):
    yml = (harp_dataset / "device.yml").read_text()
    mod = _module(harp_dataset)
    mod.DEVICE_METADATA = yml
    (harp_dataset / "device.yml").unlink()
    assert HarpDevice(harp_dataset, module=mod).device_schema.whoAmI == mod.WHO_AM_I


def test_no_module_and_no_yml_is_load_error(harp_dataset):
    (harp_dataset / "device.yml").unlink()
    assert HarpDevice(harp_dataset).load().has_error


def test_registers_are_children(harp_dataset):
    dev = HarpDevice(harp_dataset, name="dev")
    reg = next(iter(dev))
    assert reg.parent is dev and reg.resolved_name == f"dev::{reg.name}"
    assert isinstance(reg, HarpRegister) and dev[reg.name] is reg


def test_device_in_class_contract_and_map(harp_dataset):
    class C(Collection):
        dev = HarpDevice(harp_dataset.name)
        many = MapFromPaths(factory=HarpDevice, include=[harp_dataset.name])

    c = C(harp_dataset.parent)
    assert [r.name for r in c.dev] == [r.name for r in c.many[harp_dataset.stem]]


def test_settings_can_be_set_after_binding(harp_dataset):
    class C(Collection):
        dev = HarpDevice(harp_dataset.name)

    c = C(harp_dataset.parent)
    c.dev.decode_enums = False
    assert C.dev.decode_enums is True and all(r.decode_enums is False for r in c.dev)


def test_registers_by_attribute(harp_dataset):
    dev = HarpDevice(harp_dataset)
    reg = next(iter(dev))
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", reg.name).lower()
    assert getattr(dev, snake) is reg


def test_optional_device_absent(tmp_path):
    class C(Collection):
        dev = optional(HarpDevice("Missing.harp"))

    c = C(tmp_path).load_all()
    assert c.dev.is_absent and list(c.dev) == [] and c.collect_errors() == []


def test_describe_hooks(harp_dataset):
    dev = HarpDevice(harp_dataset)
    assert dev._describe_details() == {} and "module" in dev._settings()
    dev.load()
    assert dev._describe_details()["n_registers"] == len(list(dev))


def test_register_exists_matches_files(harp_dataset):
    dev = HarpDevice(harp_dataset)
    assert {r.exists() for r in dev} == {True, False}  # fixture writes only some registers


class _FakeResponse:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise harp_contract.requests.HTTPError(f"HTTP {self.status_code}")


class TestDeviceYmlCaching:
    @pytest.fixture(autouse=True)
    def _clear_caches(self):
        harp_contract._fetch_yml_bytes_from_who_am_i.cache_clear()
        harp_contract._fetch_yml_bytes_from_url.cache_clear()
        yield
        harp_contract._fetch_yml_bytes_from_who_am_i.cache_clear()
        harp_contract._fetch_yml_bytes_from_url.cache_clear()

    @pytest.fixture
    def fake_get(self, monkeypatch):
        calls = []
        responses = {}

        def get(url, **kwargs):
            calls.append(url)
            return responses.get(url, _FakeResponse(b"", 404))

        monkeypatch.setattr(harp_contract.requests, "get", get)
        monkeypatch.setattr(
            harp_contract,
            "fetch_who_am_i_list",
            lambda: {1234: {"repositoryUrl": "https://github.com/harp-tech/device.dev"}},
        )
        return calls, responses

    def test_who_am_i_yml_fetched_once(self, fake_get, harp_dataset):
        calls, responses = fake_get
        responses["https://raw.githubusercontent.com/harp-tech/device.dev/main/device.yml"] = _FakeResponse(
            DEVICE_YML.encode()
        )

        first = harp_contract.fetch_yml_from_who_am_i(1234)
        second = harp_contract.fetch_yml_from_who_am_i(1234)
        HarpDevice(harp_dataset, device_yml_hint=DeviceYmlByWhoAmI(who_am_i=1234)).load()

        assert len(calls) == 1
        assert first is not second
        assert first.getvalue() == second.getvalue() == DEVICE_YML.encode()

    def test_url_yml_fetched_once(self, fake_get, harp_dataset):
        calls, responses = fake_get
        url = "https://example.org/device.yml"
        responses[url] = _FakeResponse(DEVICE_YML.encode())

        for _ in range(2):
            device = HarpDevice(harp_dataset, device_yml_hint=DeviceYmlByUrl(url=url)).load()
            assert device.device_schema.whoAmI == 1234

        assert calls == [url]

    def test_failed_fetch_is_not_cached(self, fake_get):
        calls, responses = fake_get
        url = "https://example.org/device.yml"

        with pytest.raises(harp_contract.requests.HTTPError):
            harp_contract._fetch_yml_bytes_from_url(url)
        responses[url] = _FakeResponse(DEVICE_YML.encode())
        assert harp_contract._fetch_yml_bytes_from_url(url) == DEVICE_YML.encode()
        assert len(calls) == 2


def test_register_resolved_path_is_its_file(harp_dataset):
    dev = _load(harp_dataset)
    assert dev["RawVoltage"].resolved_path == harp_dataset / "Dev_34.bin"
    assert dev["RawVoltage"].resolved_path.exists()
    assert dev["RawVoltage"].path is None  # no declared path of its own


def test_missing_register_reports_expected_file(harp_dataset):
    dev = _load(harp_dataset)
    missing = dev["NeverLogged"].load()
    assert missing.resolved_path == harp_dataset / "Dev_37.bin" and not missing.resolved_path.exists()
    assert "Dev_37.bin" in str(missing._data.exception)
    described = next(r for r in dev.describe()["children"] if r["name"] == "NeverLogged")
    assert described["state"]["resolved_path"].endswith("Dev.harp/Dev_37.bin")
    assert described["state"]["status"] == "error"


def test_chunked_register_resolves_first_chunk(harp_dataset):
    (harp_dataset / "Dev_34.bin").rename(harp_dataset / "Dev_34_0.bin")
    (harp_dataset / "Dev_34_1.bin").write_bytes((harp_dataset / "Dev_34_0.bin").read_bytes())
    dev = _load(harp_dataset)
    assert dev["RawVoltage"].resolved_path == harp_dataset / "Dev_34_0.bin"
    assert len(dev["RawVoltage"].data) == 4


def test_missing_device_folder_is_one_load_error(harp_dataset):
    yml = harp_dataset / "device.yml"
    dev = HarpDevice(harp_dataset.parent / "Missing.harp", device_yml_hint=DeviceYmlByFile(path=yml)).load()
    assert dev.has_error and isinstance(dev._data.exception, FileNotFoundError)
    assert "Missing.harp" in str(dev._data.exception) and list(dev) == []
