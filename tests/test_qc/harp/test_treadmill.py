from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from contraqctor.qc.base import Status
from contraqctor.qc.harp.treadmill import HarpTreadmillTestSuite


class MockHarpRegister:
    def __init__(self, name, data=None, has_data=True):
        self.name = name
        self._data = data
        self._has_data = has_data

    @property
    def has_data(self):
        return self._has_data

    @property
    def data(self):
        if not self._has_data:
            raise ValueError(f"Register {self.name} has no data")
        return self._data

    def read(self):
        return self._data

    def exists(self):
        return self._has_data


class MockHarpDevice:
    def __init__(self, name="Treadmill", registers=None, whoami=1402):
        self.whoami = whoami
        self.name = name
        self._registers = registers or {}
        self._create_default_registers()
        self.device_schema = Mock(
            whoAmI=self.whoami,
            firmwareVersion="1.2.3",
            name=name,
            registers={"WhoAmI": {}, "SensorData": {}, "SensorDataDispatchRate": {}, "TorqueLimitState": {}},
        )

    def _create_default_registers(self):
        if not self._registers:
            whoami_df = pd.DataFrame(
                {"value": [self.whoami], "message_type": ["Read"]}, index=pd.Index([0.0], name="Seconds")
            )
            time_index = np.linspace(0, 10, 1000)
            np.random.seed(0)
            encoder = np.cumsum(np.random.randint(1, 5, len(time_index)))
            torque = np.random.uniform(1000, 3000, len(time_index))
            sensor_df = pd.DataFrame(
                {
                    "encoder": encoder,
                    "torque": torque,
                    "message_type": ["Event"] * len(time_index),
                },
                index=pd.Index(time_index, name="Seconds"),
            )
            dispatch_rate_df = pd.DataFrame(
                {"value": [100], "message_type": ["Read"]}, index=pd.Index([0.0], name="Seconds")
            )
            torque_limit_df = pd.DataFrame(
                {"value": [0] * len(time_index), "message_type": ["Event"] * len(time_index)},
                index=pd.Index(time_index, name="Seconds"),
            )
            self._registers = {
                "WhoAmI": MockHarpRegister("WhoAmI", whoami_df),
                "SensorData": MockHarpRegister("SensorData", sensor_df),
                "SensorDataDispatchRate": MockHarpRegister("SensorDataDispatchRate", dispatch_rate_df),
                "TorqueLimitState": MockHarpRegister("TorqueLimitState", torque_limit_df),
            }

    def __getitem__(self, key):
        if key not in self._registers:
            raise KeyError(f"Register {key} not found")
        return self._registers[key]

    def __iter__(self):
        for reg in self._registers.values():
            yield reg


@pytest.fixture
def mock_treadmill_device():
    return MockHarpDevice(whoami=1402)


@pytest.fixture
def mock_treadmill_device_bad_rate():
    device = MockHarpDevice(whoami=1402)
    time_index = np.cumsum(np.random.uniform(0.0005, 0.0015, 1000))
    encoder = np.cumsum(np.random.randint(1, 5, len(time_index)))
    torque = np.random.uniform(100, 2000, len(time_index))
    sensor_df = pd.DataFrame(
        {"encoder": encoder, "torque": torque, "message_type": ["Event"] * len(time_index)},
        index=pd.Index(time_index, name="Seconds"),
    )
    device._registers["SensorData"] = MockHarpRegister("SensorData", sensor_df)
    return device


@pytest.fixture
def mock_treadmill_device_zero_ticks():
    device = MockHarpDevice(whoami=1402)
    time_index = np.linspace(0, 10, 1000)
    encoder = np.zeros(len(time_index))
    torque = np.random.uniform(100, 2000, len(time_index))
    sensor_df = pd.DataFrame(
        {"encoder": encoder, "torque": torque, "message_type": ["Event"] * len(time_index)},
        index=pd.Index(time_index, name="Seconds"),
    )
    device._registers["SensorData"] = MockHarpRegister("SensorData", sensor_df)
    return device


@pytest.fixture
def mock_treadmill_device_bad_torque():
    device = MockHarpDevice(whoami=1402)
    time_index = np.linspace(0, 10, 1000)
    encoder = np.cumsum(np.random.randint(1, 5, len(time_index)))
    torque = np.concatenate(
        [
            np.random.uniform(0, 5, 500),  # too low
            np.random.uniform(4020, 4090, 500),  # too high
        ]
    )
    sensor_df = pd.DataFrame(
        {"encoder": encoder, "torque": torque, "message_type": ["Event"] * 1000},
        index=pd.Index(time_index, name="Seconds"),
    )
    device._registers["SensorData"] = MockHarpRegister("SensorData", sensor_df)
    return device


@pytest.fixture
def mock_treadmill_device_tripwire():
    device = MockHarpDevice(whoami=1402)
    time_index = np.linspace(0, 10, 1000)
    torque_limit = np.zeros(len(time_index))
    torque_limit[[100, 200]] = 1
    torque_limit_df = pd.DataFrame(
        {"value": torque_limit, "message_type": ["Event"] * len(time_index)},
        index=pd.Index(time_index, name="Seconds"),
    )
    device._registers["TorqueLimitState"] = MockHarpRegister("TorqueLimitState", torque_limit_df)
    return device


class TestHarpTreadmillTestSuite:
    def test_init(self, mock_treadmill_device):
        suite = HarpTreadmillTestSuite(mock_treadmill_device)
        suite.setup_suite()
        assert suite.harp_device == mock_treadmill_device
        assert "encoder" in suite._data.columns
        assert "torque" in suite._data.columns

    def test_sampling_rate(self, mock_treadmill_device, mock_treadmill_device_bad_rate):
        suite = HarpTreadmillTestSuite(mock_treadmill_device)
        suite.setup_suite()
        result = suite.test_sampling_rate()
        assert result.status == Status.PASSED
        assert result.message is not None and "Sampling rate is" in result.message

        suite = HarpTreadmillTestSuite(mock_treadmill_device_bad_rate)
        suite.setup_suite()
        result = suite.test_sampling_rate()
        assert result.status == Status.FAILED
        assert result.message is not None and "not within nominal values" in result.message

    def test_encoder(self, mock_treadmill_device, mock_treadmill_device_zero_ticks):
        suite = HarpTreadmillTestSuite(mock_treadmill_device)
        suite.setup_suite()
        result = suite.test_encoder()
        assert result.status == Status.PASSED
        assert result.message is not None and "All encoder metrics" in result.message
        assert "total_ticks" in result.result

        suite = HarpTreadmillTestSuite(mock_treadmill_device_zero_ticks)
        suite.setup_suite()
        result = suite.test_encoder()
        assert result.status == Status.FAILED
        assert result.message is not None and "Total ticks is zero" in result.message

    def test_movement(self, mock_treadmill_device, mock_treadmill_device_zero_ticks):
        suite = HarpTreadmillTestSuite(mock_treadmill_device)
        suite.setup_suite()
        result = suite.test_movement()
        assert result.status == Status.PASSED
        assert result.result["total_abs_ticks"] >= 200

        suite = HarpTreadmillTestSuite(mock_treadmill_device_zero_ticks)
        suite.setup_suite()
        result = suite.test_movement()
        assert result.status == Status.FAILED
        assert result.message is not None and "barely moved" in result.message

    def test_movement_counts_back_and_forth(self, mock_treadmill_device):
        # Oscillating encoder: net displacement ~0 but total absolute ticks is large.
        encoder = np.tile([0, 50], 500)
        df = mock_treadmill_device["SensorData"].data
        df["encoder"] = encoder
        suite = HarpTreadmillTestSuite(mock_treadmill_device)
        suite.setup_suite()
        result = suite.test_movement()
        assert result.status == Status.PASSED
        assert abs(result.result["net_ticks"]) <= 50

    def test_movement_threshold(self, mock_treadmill_device):
        df = mock_treadmill_device["SensorData"].data
        df["encoder"] = np.concatenate([np.zeros(500), np.full(500, 100)])
        result_default = HarpTreadmillTestSuite(mock_treadmill_device)
        result_default.setup_suite()
        assert result_default.test_movement().status == Status.FAILED

        suite = HarpTreadmillTestSuite(mock_treadmill_device, min_total_ticks=50)
        suite.setup_suite()
        assert suite.test_movement().status == Status.PASSED

    def test_movement_wraparound(self, mock_treadmill_device):
        df = mock_treadmill_device["SensorData"].data
        df["encoder"] = np.concatenate([np.full(500, 2**32 - 5), np.full(500, 5)])
        suite = HarpTreadmillTestSuite(mock_treadmill_device, min_total_ticks=11)
        suite.setup_suite()
        result = suite.test_movement()
        assert result.result["total_abs_ticks"] == 10
        assert result.status == Status.FAILED

    def test_torque_range(self, mock_treadmill_device, mock_treadmill_device_bad_torque):
        suite = HarpTreadmillTestSuite(mock_treadmill_device)
        suite.setup_suite()
        result = suite.test_torque_range()
        assert result.status == Status.PASSED
        assert result.message is not None
        assert result.result is not None

        suite = HarpTreadmillTestSuite(mock_treadmill_device_bad_torque)
        suite.setup_suite()
        result = suite.test_torque_range()
        assert result.status == Status.FAILED
        assert result.message is not None
        assert result.result is not None

    def test_torque_limit_tripwire_skips_unrecorded_register(self, mock_treadmill_device):
        mock_treadmill_device._registers["TorqueLimitState"] = MockHarpRegister("TorqueLimitState", has_data=False)
        result = HarpTreadmillTestSuite(mock_treadmill_device).test_torque_limit_tripwire()
        assert result.status == Status.SKIPPED

    def test_torque_limit_tripwire(self, mock_treadmill_device, mock_treadmill_device_tripwire):
        suite = HarpTreadmillTestSuite(mock_treadmill_device)
        result = suite.test_torque_limit_tripwire()
        assert result.status == Status.PASSED
        assert result.result == 0
        assert result.message is not None and "Torque limit tripwire was never triggered" in result.message

        suite = HarpTreadmillTestSuite(mock_treadmill_device_tripwire)
        result = suite.test_torque_limit_tripwire()
        assert result.status == Status.FAILED
        assert result.result == 2
        assert result.message is not None and "triggered 2 times" in result.message
