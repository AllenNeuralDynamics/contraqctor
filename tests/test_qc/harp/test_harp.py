"""Tests for the QC harp module."""

from unittest.mock import Mock

import pandas as pd
import pytest
import semver

from contraqctor.contract.base import optional
from contraqctor.contract.harp import HarpDevice
from contraqctor.qc.base import Status
from contraqctor.qc.harp import HarpDeviceTestSuite, HarpHubTestSuite


# Mock classes
class MockHarpRegister:
    """Mock HarpRegister class for testing."""

    def __init__(self, name, data=None, has_data=True):
        self.name = name
        self._data = data
        self._has_data = has_data
        self.optional = False
        self.resolved_path = f"{name}.bin"

    def exists(self):
        return self._has_data

    @property
    def has_data(self):
        return self._has_data

    @property
    def data(self):
        if not self._has_data:
            raise ValueError(f"Register {self.name} has no data")
        return self._data


class MockDeviceReader:
    """Mock DeviceReader class for testing."""

    def __init__(self, whoami=1234, firmware_version="1.2.3", device_name="MockDevice"):
        self.device = Mock(
            whoAmI=whoami,
            firmwareVersion=firmware_version,
            name=device_name,
            registers={
                "WhoAmI": {},
                "FirmwareVersionHigh": {},
                "FirmwareVersionLow": {},
                "CoreVersionHigh": {},
                "CoreVersionLow": {},
                "OperationControl": {},
                "ClockConfiguration": {},
            },
        )


class MockHarpDevice:
    """Mock HarpDevice class for testing."""

    def __init__(self, name="TestDevice", registers=None, whoami=1234):
        self.name = name
        self.is_absent = False
        self.optional = False
        self._registers = registers or {}
        self._create_default_registers()
        self.device_schema = MockDeviceReader(whoami=whoami).device

    def _create_default_registers(self):
        """Create default registers if none are provided."""
        if not self._registers:
            whoami_df = pd.DataFrame({"value": [1234], "message_type": ["Read"]}, index=pd.Index([0.0], name="Seconds"))

            fw_high_df = pd.DataFrame({"value": [1], "message_type": ["Read"]}, index=pd.Index([0.1], name="Seconds"))

            fw_low_df = pd.DataFrame({"value": [2], "message_type": ["Read"]}, index=pd.Index([0.2], name="Seconds"))

            core_high_df = pd.DataFrame({"value": [3], "message_type": ["Read"]}, index=pd.Index([0.3], name="Seconds"))

            core_low_df = pd.DataFrame({"value": [4], "message_type": ["Read"]}, index=pd.Index([0.4], name="Seconds"))

            op_control_df = pd.DataFrame(
                {"value": [1, 2], "message_type": ["Read", "Write"]},
                index=pd.Index([0.5, 0.6], name="Seconds"),
            )

            clock_config_df = pd.DataFrame(
                {"value": [0x0], "message_type": ["Read"]}, index=pd.Index([0.7], name="Seconds")
            )

            self._registers = {
                "WhoAmI": MockHarpRegister("WhoAmI", whoami_df),
                "FirmwareVersionHigh": MockHarpRegister("FirmwareVersionHigh", fw_high_df),
                "FirmwareVersionLow": MockHarpRegister("FirmwareVersionLow", fw_low_df),
                "CoreVersionHigh": MockHarpRegister("CoreVersionHigh", core_high_df),
                "CoreVersionLow": MockHarpRegister("CoreVersionLow", core_low_df),
                "OperationControl": MockHarpRegister("OperationControl", op_control_df),
                "ClockConfiguration": MockHarpRegister("ClockConfiguration", clock_config_df),
            }

    def __getitem__(self, key):
        """Get register by name."""
        if key not in self._registers:
            raise KeyError(f"Register {key} not found")
        return self._registers[key]

    def __iter__(self):
        """Generator for all data streams."""
        for reg in self._registers.values():
            yield reg


@pytest.fixture
def mock_harp_device():
    """Fixture for a mock HarpDevice."""
    return MockHarpDevice()


@pytest.fixture
def mock_harp_device_commands():
    """Fixture for mock HarpDevice commands."""
    op_control_df = pd.DataFrame(
        {"value": [1, 2], "message_type": ["Read", "Write"]}, index=pd.Index([0.5, 0.6], name="Seconds")
    )

    test_reg_df = pd.DataFrame(
        {"value": [1, 2, 3], "message_type": ["Write", "Write", "Write"]},
        index=pd.Index([1.0, 1.1, 1.2], name="Seconds"),
    )

    registers = {
        "OperationControl": MockHarpRegister("OperationControl", op_control_df),
        "TestReg": MockHarpRegister("TestReg", test_reg_df),
    }

    return MockHarpDevice(name="CommandDevice", registers=registers)


@pytest.fixture
def clock_generator_device():
    """Fixture for a clock generator device."""
    clock_config_df = pd.DataFrame({"value": [0x2], "message_type": ["Read"]}, index=pd.Index([0.7], name="Seconds"))

    registers = {
        "ClockConfiguration": MockHarpRegister("ClockConfiguration", clock_config_df),
        "OperationControl": MockHarpRegister(
            "OperationControl",
            pd.DataFrame({"value": [1], "message_type": ["Write"]}, index=pd.Index([1.0], name="Seconds")),
        ),
    }

    return MockHarpDevice(name="ClockGenerator", registers=registers)


@pytest.fixture
def subordinate_devices():
    """Fixture for subordinate devices."""
    devices = []

    for i in range(3):
        clock_config_df = pd.DataFrame(
            {"value": [0x0], "message_type": ["Read"]}, index=pd.Index([0.7], name="Seconds")
        )

        op_control_df = pd.DataFrame(
            {"value": [1], "message_type": ["Write"]}, index=pd.Index([1.01 + i * 0.01], name="Seconds")
        )

        registers = {
            "ClockConfiguration": MockHarpRegister("ClockConfiguration", clock_config_df),
            "OperationControl": MockHarpRegister("OperationControl", op_control_df),
        }

        devices.append(MockHarpDevice(name=f"Device{i}", registers=registers))

    return devices


class TestHarpDeviceTestSuite:
    """Tests for the HarpDeviceTestSuite class."""

    def test_init(self, mock_harp_device, mock_harp_device_commands):
        """Test initializing the HarpDeviceTestSuite."""
        suite = HarpDeviceTestSuite(mock_harp_device, mock_harp_device_commands, min_core_version="1.0.0")

        assert suite.harp_device == mock_harp_device
        assert suite.harp_device_commands == mock_harp_device_commands
        assert suite.min_core_version == "1.0.0"

    def test_get_whoami(self, mock_harp_device):
        """Test _get_whoami method."""
        suite = HarpDeviceTestSuite(mock_harp_device)

        whoami = suite._get_whoami(mock_harp_device)
        assert whoami == 1234

    def test_get_last_read(self, mock_harp_device):
        """Test _get_last_read method."""
        suite = HarpDeviceTestSuite(mock_harp_device)

        last_read = suite._get_last_read(mock_harp_device["WhoAmI"])
        assert last_read is not None
        assert last_read["value"] == 1234

        op_control_df = pd.DataFrame(
            {"value": [1, 2], "message_type": ["Write", "Write"]}, index=pd.Index([0.5, 0.6], name="Seconds")
        )

        mock_harp_device._registers["NoReadReg"] = MockHarpRegister("NoReadReg", op_control_df)
        assert suite._get_last_read(mock_harp_device["NoReadReg"]) is None

        mock_harp_device._registers["NoDataReg"] = MockHarpRegister("NoDataReg", None, has_data=False)
        with pytest.raises(ValueError):
            suite._get_last_read(mock_harp_device["NoDataReg"])

    def test_has_whoami(self, mock_harp_device):
        """Test test_has_whoami method."""
        suite = HarpDeviceTestSuite(mock_harp_device)

        result = suite.test_has_whoami()
        assert result.status == Status.PASSED
        assert result.result == 1234

        mock_harp_device._registers["WhoAmI"] = MockHarpRegister("WhoAmI", pd.DataFrame())
        result = suite.test_has_whoami()
        assert result.status == Status.FAILED
        assert "empty" in result.message.lower()

        mock_harp_device._registers["WhoAmI"] = MockHarpRegister("WhoAmI", None, has_data=False)
        result = suite.test_has_whoami()
        assert result.status == Status.FAILED
        assert "does not have loaded data" in result.message.lower()

        whoami_df = pd.DataFrame(
            {
                "value": [10000],  # Outside valid range
                "message_type": ["Read"],
            },
            index=pd.Index([0.0], name="Seconds"),
        )
        mock_harp_device._registers["WhoAmI"] = MockHarpRegister("WhoAmI", whoami_df)
        result = suite.test_has_whoami()
        assert result.status == Status.FAILED
        assert "not in the range" in result.message.lower()

    def test_match_whoami_to_yml(self, mock_harp_device):
        """Test test_match_whoami_to_yml method."""
        suite = HarpDeviceTestSuite(mock_harp_device)

        result = suite.test_match_whoami_to_yml()
        assert result.status == Status.PASSED

        mock_harp_device.device_schema.whoAmI = 5678
        result = suite.test_match_whoami_to_yml()
        assert result.status == Status.FAILED

    def test_read_dump_is_complete(self, mock_harp_device):
        """Test test_read_dump_is_complete method."""
        suite = HarpDeviceTestSuite(mock_harp_device)

        result = suite.test_read_dump_is_complete()
        assert result.status == Status.PASSED

        no_read_df = pd.DataFrame(
            {"value": [1], "message_type": ["Write"]},
            index=pd.Index([1.0], name="Seconds"),
        )
        suite.harp_device._registers["NoReadReg"] = MockHarpRegister("NoReadReg", no_read_df)
        result = suite.test_read_dump_is_complete()
        assert result.status == Status.FAILED
        assert "missing_registers" in result.context

    def test_request_response(self, mock_harp_device, mock_harp_device_commands):
        """Test test_request_response method."""
        suite = HarpDeviceTestSuite(mock_harp_device, mock_harp_device_commands)

        test_reg_df = pd.DataFrame(
            {"value": [1, 2, 3], "message_type": ["Write", "Write", "Write"]},
            index=pd.Index([1.1, 1.2, 1.3], name="Seconds"),
        )
        mock_harp_device._registers["TestReg"] = MockHarpRegister("TestReg", test_reg_df)

        result = suite.test_request_response()
        assert result.status == Status.PASSED

        test_reg_df = pd.DataFrame(
            {
                "value": [1],  # Only one response
                "message_type": ["Write"],
            },
            index=pd.Index([1.1], name="Seconds"),
        )
        mock_harp_device._registers["TestReg"] = MockHarpRegister("TestReg", test_reg_df)

        result = suite.test_request_response()
        assert result.status == Status.FAILED
        assert "register_errors" in result.context

        suite = HarpDeviceTestSuite(mock_harp_device, None)
        result = suite.test_request_response()
        assert result.status == Status.SKIPPED

    def test_request_response_reports_only_missed_requests(self, mock_harp_device, mock_harp_device_commands):
        """Failure context lists only the unanswered requests, not every request timestamp."""
        suite = HarpDeviceTestSuite(mock_harp_device, mock_harp_device_commands)
        # Requests at 1.0, 1.1, 1.2; replies only for the first and last.
        test_reg_df = pd.DataFrame(
            {"value": [1, 3], "message_type": ["Write", "Write"]},
            index=pd.Index([1.05, 1.25], name="Seconds"),
        )
        mock_harp_device._registers["TestReg"] = MockHarpRegister("TestReg", test_reg_df)

        result = suite.test_request_response()
        assert result.status == Status.FAILED
        (error,) = [e for e in result.context["register_errors"] if e["register"] == "TestReg"]
        assert error["missed_count"] == 1
        assert error["missed_requests_timestamps"] == ["1.100000"]
        assert "requests_timestamps" not in error

    def test_request_response_skips_absent_commands(self, mock_harp_device, tmp_path):
        """An absent optional commands device takes the same skip path as None."""
        commands = optional(HarpDevice(tmp_path / "missing.harp")).load()
        assert commands.is_absent

        suite = HarpDeviceTestSuite(mock_harp_device, commands)
        result = suite.test_request_response()
        expected = HarpDeviceTestSuite(mock_harp_device, None).test_request_response()
        assert result.status == Status.SKIPPED
        assert result.message == expected.message

    def test_request_response_fails_without_operation_control_file(self, mock_harp_device, tmp_path):
        """Commands recorded without an OperationControl file fail: there is no reference to match requests."""
        folder = tmp_path / "Dev.harp"
        folder.mkdir()
        (folder / "device.yml").write_text(
            "device: Dev\nwhoAmI: 1234\nfirmwareVersion: '1.0'\nhardwareTargets: '1.0'\nregisters: {}\n"
        )
        commands = optional(HarpDevice(folder), include_children=True).load()
        assert not commands["OperationControl"].exists()

        result = HarpDeviceTestSuite(mock_harp_device, commands).test_request_response()
        assert result.status == Status.FAILED
        assert "no OperationControl command was recorded" in result.message

    def test_request_response_fails_without_operation_control_write(self, mock_harp_device, mock_harp_device_commands):
        """OperationControl recorded but never written fails with a message saying so, instead of raising."""
        reads_only = pd.DataFrame({"value": [0], "message_type": ["Read"]}, index=pd.Index([1.0], name="Seconds"))
        mock_harp_device_commands._registers["OperationControl"] = MockHarpRegister("OperationControl", reads_only)

        result = HarpDeviceTestSuite(mock_harp_device, mock_harp_device_commands).test_request_response()
        assert result.status == Status.FAILED
        assert "never written" in result.message

    def test_request_response_skips_unloaded_missing_optional_commands(self, mock_harp_device, tmp_path):
        """A missing optional commands device skips even when it was never loaded."""
        commands = optional(HarpDevice(tmp_path / "missing.harp"))
        assert not commands.is_absent

        suite = HarpDeviceTestSuite(mock_harp_device, commands)
        assert suite.test_request_response().status == Status.SKIPPED

    def test_registers_are_monotonicity(self, mock_harp_device):
        """Test test_registers_are_monotonicity method."""
        suite = HarpDeviceTestSuite(mock_harp_device)

        result = suite.test_registers_are_monotonicity()
        assert result.status == Status.PASSED

        non_monotonic_df = pd.DataFrame(
            {"value": [1, 2, 3], "message_type": ["Read", "Read", "Read"]},
            index=pd.Index([0.3, 0.2, 0.4], name="Seconds"),
        )  # Non-monotonic index
        mock_harp_device._registers["NonMonotonic"] = MockHarpRegister("NonMonotonic", non_monotonic_df)

        result = suite.test_registers_are_monotonicity()
        assert result.status == Status.FAILED
        assert "register_errors" in result.context

    def test_try_parse_semver(self):
        """Test _try_parse_semver method."""
        suite = HarpDeviceTestSuite(MockHarpDevice())

        version = suite._try_parse_semver("1.2.3")
        assert isinstance(version, semver.Version)
        assert str(version) == "1.2.3"

        version = suite._try_parse_semver("1.2")
        assert isinstance(version, semver.Version)
        assert str(version) == "1.2.0"

        version = suite._try_parse_semver("invalid")
        assert version is None

    def test_fw_version_matches_reader(self, mock_harp_device):
        """Test test_fw_version_matches_reader method."""
        mock_harp_device.device_schema.firmwareVersion = "1.2.0"

        fw_high_df = pd.DataFrame({"value": [1], "message_type": ["Read"]}, index=pd.Index([0.1], name="Seconds"))

        fw_low_df = pd.DataFrame({"value": [2], "message_type": ["Read"]}, index=pd.Index([0.2], name="Seconds"))

        mock_harp_device._registers["FirmwareVersionHigh"] = MockHarpRegister("FirmwareVersionHigh", fw_high_df)
        mock_harp_device._registers["FirmwareVersionLow"] = MockHarpRegister("FirmwareVersionLow", fw_low_df)

        suite = HarpDeviceTestSuite(mock_harp_device)

        result = suite.test_fw_version_matches_reader()
        assert result.status == Status.PASSED

        mock_harp_device.device_schema.firmwareVersion = "1.3.0"
        result = suite.test_fw_version_matches_reader()
        assert result.status == Status.WARNING

        mock_harp_device.device_schema.firmwareVersion = "1.1.0"
        result = suite.test_fw_version_matches_reader()
        assert result.status == Status.WARNING

        mock_harp_device.device_schema.firmwareVersion = "invalid"
        result = suite.test_fw_version_matches_reader()
        assert result.status == Status.FAILED

    def test_core_version(self, mock_harp_device):
        """Test test_core_version method."""
        core_high_df = pd.DataFrame({"value": [2], "message_type": ["Read"]}, index=pd.Index([0.3], name="Seconds"))

        core_low_df = pd.DataFrame({"value": [0], "message_type": ["Read"]}, index=pd.Index([0.4], name="Seconds"))

        mock_harp_device._registers["CoreVersionHigh"] = MockHarpRegister("CoreVersionHigh", core_high_df)
        mock_harp_device._registers["CoreVersionLow"] = MockHarpRegister("CoreVersionLow", core_low_df)

        suite = HarpDeviceTestSuite(mock_harp_device)
        result = suite.test_core_version()
        assert result.status == Status.SKIPPED

        suite = HarpDeviceTestSuite(mock_harp_device, min_core_version="2.0.0")
        result = suite.test_core_version()
        assert result.status == Status.PASSED

        suite = HarpDeviceTestSuite(mock_harp_device, min_core_version="2.1.0")
        result = suite.test_core_version()
        assert result.status == Status.FAILED
        assert "Consider updating the device firmware" in result.message

        suite = HarpDeviceTestSuite(mock_harp_device, min_core_version="1.9.0")
        result = suite.test_core_version()
        assert result.status == Status.WARNING
        assert "is less than the device's version" in result.message

        suite = HarpDeviceTestSuite(mock_harp_device, min_core_version="invalid")
        result = suite.test_core_version()
        assert result.status == Status.SKIPPED

    @pytest.mark.parametrize(
        "test_name, register",
        [
            ("test_fw_version_matches_reader", "FirmwareVersionLow"),
            ("test_core_version", "CoreVersionHigh"),
        ],
    )
    def test_version_without_read_message_fails(self, mock_harp_device, test_name, register):
        """A version register with no READ message fails the test instead of raising."""
        no_read_df = pd.DataFrame({"value": [1], "message_type": ["Write"]}, index=pd.Index([0.1], name="Seconds"))
        mock_harp_device._registers[register] = MockHarpRegister(register, no_read_df)

        suite = HarpDeviceTestSuite(mock_harp_device, min_core_version="1.0.0")
        result = getattr(suite, test_name)()
        assert result.status == Status.FAILED

    def test_fw_version_missing_from_schema_fails(self, mock_harp_device):
        """A schema without a firmwareVersion fails the test instead of raising."""
        mock_harp_device.device_schema.firmwareVersion = None
        result = HarpDeviceTestSuite(mock_harp_device).test_fw_version_matches_reader()
        assert result.status == Status.FAILED


class TestHarpHubTestSuite:
    """Tests for the HarpHubTestSuite class."""

    def test_init(self, clock_generator_device, subordinate_devices):
        """Test initializing the HarpHubTestSuite."""
        suite = HarpHubTestSuite(clock_generator_device, subordinate_devices)

        assert suite.clock_generator_device == clock_generator_device
        assert len(suite.devices) == len(subordinate_devices)
        assert suite.read_dump_jitter_threshold_s == 0.05  # Default value

    def test_clock_generator_reg(self, clock_generator_device, subordinate_devices):
        """Test test_clock_generator_reg method."""
        suite = HarpHubTestSuite(clock_generator_device, subordinate_devices)

        result = suite.test_clock_generator_reg()
        assert result.status == Status.PASSED

        clock_config_df = pd.DataFrame(
            {"value": [0x0], "message_type": ["Read"]}, index=pd.Index([0.7], name="Seconds")
        )

        clock_generator_device._registers["ClockConfiguration"] = MockHarpRegister(
            "ClockConfiguration", clock_config_df
        )
        result = suite.test_clock_generator_reg()
        assert result.status == Status.FAILED

        del clock_generator_device._registers["ClockConfiguration"]
        result = suite.test_clock_generator_reg()
        assert result.status == Status.FAILED

    def test_devices_are_subordinate(self, clock_generator_device, subordinate_devices):
        """Test test_devices_are_subordinate method."""
        suite = HarpHubTestSuite(clock_generator_device, subordinate_devices)

        results = list(suite.test_devices_are_subordinate())
        assert all(r.status == Status.PASSED for r in results)

        clock_config_df = pd.DataFrame(
            {"value": [0x2], "message_type": ["Read"]}, index=pd.Index([0.7], name="Seconds")
        )

        subordinate_devices[0]._registers["ClockConfiguration"] = MockHarpRegister(
            "ClockConfiguration", clock_config_df
        )

        results = list(suite.test_devices_are_subordinate())
        assert any(r.status == Status.FAILED for r in results)
        assert any("is not subordinate" in r.message for r in results)

        del subordinate_devices[1]._registers["ClockConfiguration"]

        results = list(suite.test_devices_are_subordinate())
        assert any(r.status == Status.FAILED for r in results)
        assert any("not present" in r.message for r in results)

    def test_get_read_dump_time(self, clock_generator_device):
        """Test _get_read_dump_time method."""
        suite = HarpHubTestSuite(clock_generator_device, [])

        time = suite._get_read_dump_time(clock_generator_device)
        assert time == 1.0

        op_control_df = pd.DataFrame(
            {
                "value": [1],
                "message_type": ["Read"],  # No WRITE
            },
            index=pd.Index([0.5], name="Seconds"),
        )

        clock_generator_device._registers["OperationControl"] = MockHarpRegister("OperationControl", op_control_df)
        time = suite._get_read_dump_time(clock_generator_device)
        assert time is None

    def test_is_read_dump_synchronized(self, clock_generator_device, subordinate_devices):
        """Test test_is_read_dump_synchronized method."""
        for i, device in enumerate(subordinate_devices):
            op_control_df = pd.DataFrame(
                {"value": [1], "message_type": ["Write"]}, index=pd.Index([1.0 + i * 0.01], name="Seconds")
            )

            device._registers["OperationControl"] = MockHarpRegister("OperationControl", op_control_df)

        suite = HarpHubTestSuite(clock_generator_device, subordinate_devices)

        results = list(suite.test_is_read_dump_synchronized())
        assert all(r.status == Status.PASSED for r in results)

        op_control_df = pd.DataFrame({"value": [1], "message_type": ["Write"]}, index=pd.Index([1.1], name="Seconds"))

        subordinate_devices[0]._registers["OperationControl"] = MockHarpRegister("OperationControl", op_control_df)

        results = list(suite.test_is_read_dump_synchronized())
        assert any(r.status == Status.FAILED for r in results)
        assert any("not synchronized" in r.message for r in results)

        suite = HarpHubTestSuite(clock_generator_device, subordinate_devices, read_dump_jitter_threshold_s=None)
        result = list(suite.test_is_read_dump_synchronized())
        assert [r.status for r in result] == [Status.SKIPPED]

    def test_missing_clock_dump(self, clock_generator_device, subordinate_devices):
        del clock_generator_device._registers["OperationControl"]
        suite = HarpHubTestSuite(clock_generator_device, subordinate_devices)

        (result,) = suite.test_is_read_dump_synchronized()
        assert result.status == Status.FAILED
        assert "Clock generator" in result.message
