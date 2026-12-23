"""Tests for the HarpSniffDetectorTestSuite class."""

from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from contraqctor.qc.base import Status
from contraqctor.qc.harp import HarpSniffDetectorTestSuite


class MockHarpRegister:
    """Mock HarpRegister class for testing."""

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


class MockHarpDevice:
    """Mock HarpDevice class for testing."""

    def __init__(self, name="SniffDetector", registers=None, whoami=1401):
        self.whoami = whoami
        self.name = name
        self._registers = registers or {}
        self._create_default_registers()
        self.device_schema = Mock(
            whoAmI=self.whoami,
            firmwareVersion="1.2.3",
            name=name,
            registers={"WhoAmI": {}, "RawVoltage": {}, "RawVoltageDispatchRate": {}},
        )

    def _create_default_registers(self):
        if not self._registers:
            whoami_df = pd.DataFrame(
                {"value": [self.whoami], "message_type": ["Read"]}, index=pd.Index([0.0], name="Seconds")
            )

            time_index = np.linspace(0, 10, 1000)
            np.random.seed(0)
            signal = np.sin(2 * np.pi * 5 * time_index) + 0.1 * np.random.randn(len(time_index))

            raw_voltage_df = pd.DataFrame(
                {"value": signal, "message_type": ["Event"] * len(time_index)},
                index=pd.Index(time_index, name="Seconds"),
            )

            # Create dispatch rate register showing 100 Hz sampling
            dispatch_rate_df = pd.DataFrame(
                {"value": [100], "message_type": ["Read"]}, index=pd.Index([0.0], name="Seconds")
            )

            self._registers = {
                "WhoAmI": MockHarpRegister("WhoAmI", whoami_df),
                "RawVoltage": MockHarpRegister("RawVoltage", raw_voltage_df),
                "RawVoltageDispatchRate": MockHarpRegister("RawVoltageDispatchRate", dispatch_rate_df),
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
def mock_sniff_device():
    """Fixture providing a mock sniff detector with good signal."""
    return MockHarpDevice(whoami=1401)


@pytest.fixture
def mock_sniff_device_wrong_whoami():
    """Fixture providing a mock sniff detector with incorrect WhoAmI."""
    return MockHarpDevice(whoami=1234)  # Not the correct sniff detector ID


@pytest.fixture
def mock_sniff_device_bad_rate():
    """Fixture providing a mock sniff detector with inconsistent sample rate."""
    device = MockHarpDevice(whoami=1401)

    np.random.seed(0)
    time_index = np.cumsum(np.random.uniform(0.0005, 0.0015, 1000))

    np.random.seed(0)
    signal = np.sin(2 * np.pi * 5 * time_index) + 0.1 * np.random.randn(len(time_index))

    raw_voltage_df = pd.DataFrame(
        {"value": signal, "message_type": ["Event"] * len(time_index)}, index=pd.Index(time_index, name="Seconds")
    )

    device._registers["RawVoltage"] = MockHarpRegister("RawVoltage", raw_voltage_df)
    return device


@pytest.fixture
def mock_sniff_device_bad_quality():
    """Fixture providing a mock sniff detector with poor signal quality."""
    device = MockHarpDevice(whoami=1401)

    time_index = np.linspace(0, 10, 1000)

    # Simulate clipping
    signal = np.sin(2 * np.pi * 5 * time_index)
    signal[signal > 0.8] = 0.8
    signal[signal < -0.8] = -0.8

    # Add clustering by quantizing
    signal = np.round(signal * 10) / 10

    raw_voltage_df = pd.DataFrame(
        {"value": signal, "message_type": ["Event"] * len(time_index)}, index=pd.Index(time_index, name="Seconds")
    )

    device._registers["RawVoltage"] = MockHarpRegister("RawVoltage", raw_voltage_df)
    return device


class TestHarpSniffDetectorTestSuite:
    """Tests for the HarpSniffDetectorTestSuite class."""

    def test_init(self, mock_sniff_device):
        """Test initializing the HarpSniffDetectorTestSuite."""
        suite = HarpSniffDetectorTestSuite(mock_sniff_device)
        suite.setup_suite()

        # Check defaults
        assert suite.harp_device == mock_sniff_device
        assert suite.fs == 100  # From fixture
        assert suite.quantization_ratio_thr == 0.1
        assert suite.clustering_thr == 0.05
        assert suite.clipping_thr == 0.05
        assert suite.sudden_jumps_thr == 0.001
        assert suite.notch_filter_freq == 50

        custom_suite = HarpSniffDetectorTestSuite(
            mock_sniff_device,
            quantization_ratio_thr=0.2,
            clustering_thr=0.1,
            clipping_thr=0.1,
            sudden_jumps_thr=0.002,
            notch_filter_freq=60,
        )

        assert custom_suite.quantization_ratio_thr == 0.2
        assert custom_suite.clustering_thr == 0.1
        assert custom_suite.clipping_thr == 0.1
        assert custom_suite.sudden_jumps_thr == 0.002
        assert custom_suite.notch_filter_freq == 60

    def test_whoami(self, mock_sniff_device, mock_sniff_device_wrong_whoami):
        """Test test_whoami method."""
        suite = HarpSniffDetectorTestSuite(mock_sniff_device)
        result = suite.test_whoami()
        assert result.status == Status.PASSED
        assert result.result is True

        suite = HarpSniffDetectorTestSuite(mock_sniff_device_wrong_whoami)
        result = suite.test_whoami()
        assert result.status == Status.FAILED
        assert "Expected WhoAmI" in result.message

    def test_sniff_detector_sampling_rate(self, mock_sniff_device, mock_sniff_device_bad_rate):
        """Test test_sniff_detector_sampling_rate method."""
        suite = HarpSniffDetectorTestSuite(mock_sniff_device)
        suite.setup_suite()
        result = suite.test_sampling_rate()
        assert result.status == Status.PASSED
        assert "Sampling rate is" in result.message

        suite = HarpSniffDetectorTestSuite(mock_sniff_device_bad_rate)
        suite.setup_suite()
        result = suite.test_sampling_rate()
        assert result.status == Status.FAILED
        assert "not within nominal values" in result.message

    def test_sniff_detector_signal_quality(self, mock_sniff_device, mock_sniff_device_bad_quality):
        """Test test_sniff_detector_signal_quality method."""
        suite = HarpSniffDetectorTestSuite(mock_sniff_device)
        suite.setup_suite()
        result = suite.test_signal_quality()
        assert result.status == Status.PASSED
        assert "All quality checks passed." in result.message
        assert "context" in dir(result)

        suite = HarpSniffDetectorTestSuite(mock_sniff_device_bad_quality)
        suite.setup_suite()
        result = suite.test_signal_quality()
        assert result.status == Status.FAILED
        assert "Some quality checks failed" in result.message

        metrics = result.context
        assert "quantization_ratio" in metrics
        assert "clustering_ratio" in metrics
        assert "min_clipping" in metrics
        assert "max_clipping" in metrics
        assert "sudden_jumps_ratio" in metrics

    def test_figure_built_without_pyplot(self, mock_sniff_device):
        """The figure is a plain Figure object and is not registered with pyplot."""
        # Large 3 Hz oscillation so that enough prominent peaks are detected
        t = mock_sniff_device["RawVoltage"].data.index
        mock_sniff_device["RawVoltage"].data["value"] = 10 * np.sin(2 * np.pi * 3 * t.values)
        suite = HarpSniffDetectorTestSuite(mock_sniff_device)
        suite.setup_suite()
        plt.close("all")
        result = suite.test_physiological_relevance()
        assert isinstance(result.context["asset"].asset, Figure)
        assert plt.get_fignums() == []

    def test_physiological_relevance_too_few_peaks(self, mock_sniff_device):
        """A flat signal has no peaks and must produce a clean failed result."""
        reg = mock_sniff_device["RawVoltage"]
        reg.data["value"] = 0.0
        suite = HarpSniffDetectorTestSuite(mock_sniff_device)
        suite.setup_suite()
        result = suite.test_physiological_relevance()
        assert result.status == Status.FAILED
        assert "Failed to detect sufficient peaks" in result.message
        assert result.result == {"num_peaks": 0}


def _make_device(signal, fs=250.0):
    t = np.arange(len(signal)) / fs
    device = MockHarpDevice(whoami=1401)
    device._registers["RawVoltage"] = MockHarpRegister(
        "RawVoltage",
        pd.DataFrame({"value": signal, "message_type": ["Event"] * len(t)}, index=pd.Index(t, name="Seconds")),
    )
    device._registers["RawVoltageDispatchRate"] = MockHarpRegister(
        "RawVoltageDispatchRate",
        pd.DataFrame({"value": [fs], "message_type": ["Read"]}, index=pd.Index([0.0], name="Seconds")),
    )
    suite = HarpSniffDetectorTestSuite(device)
    suite.setup_suite()
    return suite


def _breathing(duration=120.0, fs=250.0, rate=5.0, amp=200.0, noise=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * fs)) / fs
    return 2000 + amp * np.sin(2 * np.pi * rate * t) + noise * rng.standard_normal(len(t))


def _dead(duration=120.0, fs=250.0, seed=0):
    rng = np.random.default_rng(seed)
    return 2000 + 3.0 * rng.standard_normal(int(duration * fs))


class TestIssue111Metrics:
    """Synthetic-signal tests for the metrics proposed in issue #111."""

    def test_amplitude(self):
        r = _make_device(_breathing()).test_amplitude()
        assert r.status == Status.PASSED
        assert r.result["amplitude"] > 100
        assert r.result["snr_db"] <= 60

        r = _make_device(_dead()).test_amplitude()
        assert r.status == Status.FAILED
        assert r.result["amplitude"] < 10

        r = _make_device(_breathing(amp=8.0, noise=0.1)).test_amplitude()
        assert r.status == Status.WARNING

    def test_amplitude_flat_signal(self):
        r = _make_device(np.full(2500, 2000.0)).test_amplitude()
        assert r.status == Status.FAILED

    def test_breathing_events(self):
        r = _make_device(_breathing()).test_breathing_events()
        assert r.status == Status.PASSED
        assert abs(r.result["mean_breathing_rate_hz"] - 5.0) < 0.5
        assert r.result["alternation_break_fraction"] < 0.01
        assert r.result["out_of_band_fraction"] < 0.05

        r = _make_device(_dead()).test_breathing_events()
        assert r.status == Status.FAILED

    def test_breathing_events_flat(self):
        r = _make_device(np.full(2500, 2000.0)).test_breathing_events()
        assert r.status == Status.FAILED

    def test_artifacts(self):
        r = _make_device(_breathing()).test_artifacts()
        assert r.status == Status.PASSED
        assert r.result["artifact_count"] == 0

        sig = _breathing()
        for start in range(0, len(sig), 2500):
            sig[start : start + 5] += 40000
        r = _make_device(sig).test_artifacts()
        assert r.result["artifact_count"] > 0
        assert r.status == Status.WARNING

    def test_rolling_window_quality(self):
        r = _make_device(_breathing()).test_rolling_window_quality()
        assert r.status == Status.PASSED
        assert r.result["good_time_fraction"] == pytest.approx(1.0)
        assert r.result["longest_good_run_s"] == pytest.approx(120.0, abs=1)

        r = _make_device(_dead()).test_rolling_window_quality()
        assert r.status == Status.FAILED

        sig = np.concatenate([_breathing(duration=40.0), _dead(duration=80.0)])
        r = _make_device(sig).test_rolling_window_quality()
        assert r.status == Status.WARNING
        assert 0.2 <= r.result["good_time_fraction"] < 0.5

    def test_overridable_thresholds(self):
        suite = HarpSniffDetectorTestSuite(MockHarpDevice(), amplitude_fail_thr=1000.0)
        assert suite.amplitude_fail_thr == 1000.0
