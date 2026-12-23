import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt, find_peaks, iirnotch
from typing_extensions import override

from ...contract.harp import HarpDevice
from .._context_extensions import ContextExportableObj
from .harp_device import HarpDeviceTypeTestSuite


class HarpSniffDetectorTestSuite(HarpDeviceTypeTestSuite):
    """Test suite for Harp Sniff Detector devices.

    Provides tests specific to the Sniff Detector device, including
    signal quality analysis and breathing rate detection.

    Attributes:
        harp_device: The Harp Sniff Detector device to test.
        data: The raw voltage data from the device.
        fs: The sampling frequency of the device.
        quantization_ratio_thr: Threshold for the quantization ratio test.
        clustering_thr: Threshold for the clustering ratio test.
        clipping_thr: Threshold for the clipping detection test.
        sudden_jumps_thr: Threshold for the sudden jumps detection test.
        notch_filter_freq: Frequency (Hz) for the notch filter.

    Examples:
        ```python
        from contraqctor.contract.harp import HarpDevice
        from contraqctor.qc.harp import HarpSniffDetectorTestSuite
        from contraqctor.qc.base import Runner

        # Create and load the sniff detector device
        device = HarpDevice("SniffDetector.harp").load()

        # Create the test suite with custom thresholds
        suite = HarpSniffDetectorTestSuite(
            device,
            quantization_ratio_thr=0.1,
            clustering_thr=0.05,
            notch_filter_freq=60  # For 60Hz power
        )

        # Run tests
        runner = Runner().add_suite(suite)
        results = runner.run_all_with_progress()
        ```
    """

    _WHOAMI = 1401
    _FULL_BIT_DEPTH = 2**12

    @override
    def __init__(
        self,
        harp_device: HarpDevice,
        quantization_ratio_thr: float = 0.1,
        clustering_thr: float = 0.05,
        clipping_thr: float = 0.05,
        sudden_jumps_thr: float = 0.001,
        notch_filter_freq: float = 50,
        amplitude_fail_thr: float = 10.0,
        amplitude_warn_thr: float = 20.0,
        artifact_z_thr: float = 8.0,
        artifact_time_warn_thr: float = 0.10,
    ):
        """Initialize the Sniff Detector test suite.

        Args:
            harp_device: The Harp Sniff Detector device to test.
            quantization_ratio_thr: Threshold for the quantization ratio test. Defaults to 0.1.
            clustering_thr: Threshold for the clustering ratio test. Defaults to 0.05.
            clipping_thr: Threshold for the clipping detection test. Defaults to 0.05.
            sudden_jumps_thr: Threshold for the sudden jumps detection test. Defaults to 0.001.
            notch_filter_freq: Frequency (Hz) for the notch filter. Defaults to 50.
            amplitude_fail_thr: Fail if the typical signal swing (raw ADC counts) is below this
                value, which indicates a dead or disconnected sensor. Defaults to 10.
            amplitude_warn_thr: Warn if the typical signal swing is below this value. Defaults to 20.
            artifact_z_thr: A spike counts as an artifact when it is more than this many standard
                deviations away from the (filtered) signal mean. Defaults to 8.
            artifact_time_warn_thr: Warn if artifacts affect more than this fraction of the
                recording. Defaults to 0.10.

        Default thresholds for the amplitude and artifact checks were calibrated on ~4.2k VR-foraging sessions (raw ``RawVoltage`` register); see
        https://github.com/AllenNeuralDynamics/contraqctor/issues/111.
        """
        super().__init__(harp_device)
        self.harp_device = harp_device
        self.quantization_ratio_thr = quantization_ratio_thr
        self.clustering_thr = clustering_thr
        self.clipping_thr = clipping_thr
        self.sudden_jumps_thr = sudden_jumps_thr
        self.notch_filter_freq = notch_filter_freq
        self.amplitude_fail_thr = amplitude_fail_thr
        self.amplitude_warn_thr = amplitude_warn_thr
        self.artifact_z_thr = artifact_z_thr
        self.artifact_time_warn_thr = artifact_time_warn_thr
        self._cache: dict = {}
        self.data: pd.Series
        self.fs: float

    @override
    def setup_suite(self) -> None:
        """Load the raw-voltage signal and sampling frequency.

        Data reads are deferred out of ``__init__`` and into ``setup_suite`` (which
        the runner calls once per suite inside its exception-handling block) so that
        a missing/corrupt register surfaces as a failed test rather than crashing
        suite construction. See :class:`contraqctor.qc.base.Suite`.
        """
        super().setup_suite()
        data = self.harp_device["RawVoltage"].data.copy()
        self.data = data[data["message_type"] == "Event"]["value"]
        self.fs = self.harp_device["RawVoltageDispatchRate"].data["value"].iloc[-1]
        self._cache = {}

    def test_sampling_rate(self):
        """Tests if the sampling rate of the sniff detector is within nominal values"""
        period = self.data.index.diff().dropna()
        mean_period = np.mean(period)
        if abs((dfps := (1.0 / mean_period)) - self.fs) > 0.1:
            return self.fail_test(
                dfps,
                f"Sampling rate is not within nominal values. Expected {self.fs} Hz but got {1.0 / mean_period:.2f} Hz",
            )
        return self.pass_test(dfps, f"Sampling rate is {dfps:.2f} Hz. Expected {self.fs} Hz")

    def test_signal_quality(self):
        """Tests the quality of the sniff detector signal by analyzing quantization, clustering, clipping, and sudden jumps."""
        metrics = {}
        TOTAL_SAMPLES = len(self.data)

        metrics["quantization_ratio"] = len(np.unique(self.data.values)) / self._FULL_BIT_DEPTH

        hist, _ = np.histogram(self.data.values, bins=self._FULL_BIT_DEPTH)
        metrics["clustering_ratio"] = np.max(hist) / TOTAL_SAMPLES

        # Check for clipping:
        tol = (np.max(self.data) - np.min(self.data)) * 0.01

        metrics["min_clipping"] = np.sum(np.abs(self.data - np.min(self.data)) < tol) / TOTAL_SAMPLES
        metrics["max_clipping"] = np.sum(np.abs(self.data - np.max(self.data)) < tol) / TOTAL_SAMPLES

        # Check for weird discontinuities
        derivative = np.diff(self.data.values) / np.diff(self.data.index)
        sudden_jumps_ratio = (np.sum(np.abs(derivative) > 3 * np.std(derivative))) / TOTAL_SAMPLES
        metrics["sudden_jumps_ratio"] = sudden_jumps_ratio

        tests = {
            "quantization_ratio": (
                metrics["quantization_ratio"] > self.quantization_ratio_thr,
                "Quantization ratio is too low. Expected at least {:.2f}% of the full bit depth".format(
                    self.quantization_ratio_thr * 100
                ),
            ),
            "clustering_ratio": (
                metrics["clustering_ratio"] < self.clustering_thr,
                f"Clustering ratio is too high. Expected less than {self.clustering_thr:.2f}",
            ),
            "min_clipping": (
                metrics["min_clipping"] < self.clipping_thr,
                f"Too much clipping at the minimum value. Expected less than {self.clipping_thr:.2f}",
            ),
            "max_clipping": (
                metrics["max_clipping"] < self.clipping_thr,
                f"Too much clipping at the maximum value. Expected less than {self.clipping_thr:.2f}",
            ),
            "sudden_jumps_ratio": (
                metrics["sudden_jumps_ratio"] < self.sudden_jumps_thr,
                f"Too many sudden jumps in the signal. Expected less than {self.sudden_jumps_thr:.2f} of the samples to have sudden jumps.",
            ),
        }

        if all(test[0] for test in tests.values()):
            return self.pass_test(metrics, "All quality checks passed.", context=metrics)
        else:
            return self.fail_test(
                metrics,
                "Some quality checks failed: " + "; ".join([test[1] for test in tests.values() if not test[0]]),
                context=metrics,
            )

    def test_physiological_relevance(self):
        """Tests if the sniff detector is actually detecting sniffs by analyzing peaks in the signal."""

        t = self.data.index.values
        signal = self.data.values
        dt = 1.0 / self.fs
        t_uniform = np.arange(t[0], t[-1], dt)

        interp_func = interp1d(t, signal, kind="linear", bounds_error=False, fill_value="extrapolate")
        y_uniform = interp_func(t_uniform)

        Q = 30.0
        b_notch, a_notch = iirnotch(self.notch_filter_freq, Q, self.fs)
        y_notch = filtfilt(b_notch, a_notch, y_uniform)

        b_high, a_high = butter(2, 0.2, "highpass", fs=self.fs)
        y_filtered = filtfilt(b_high, a_high, y_notch)

        b_low, a_low = butter(2, 15, "lowpass", fs=self.fs)
        y_filtered = filtfilt(b_low, a_low, y_filtered)

        peaks, _ = find_peaks(y_filtered, height=0.5 * np.std(y_filtered), prominence=2.5)

        # Create the asset and pass it in the context
        fig = Figure(figsize=(10, 8))
        axes = fig.subplots(2, 1)

        axes[0].plot(t_uniform, y_uniform, "b-")
        axes[0].plot(t_uniform[peaks], y_uniform[peaks], "ro")
        axes[0].set_title("Filtered Breathing Signal with Detected Peaks")
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("Amplitude")
        middle_time = (t_uniform[0] + t_uniform[-1]) / 2
        axes[0].set_xlim(middle_time - 30 / 2, middle_time + 30 / 2)

        context = ContextExportableObj.as_context(fig)

        if len(peaks) >= 2:
            ipi = np.diff(peaks) * dt
            breathing_rate = 1.0 / np.mean(ipi)
            metrics = {
                "num_peaks": len(peaks),
                "mean_ipi": np.mean(ipi),
                "std_ipi": np.std(ipi),
                "breathing_rate_hz": breathing_rate,
                "perc99": 1.0 / np.percentile(ipi, 0.99),
                "perc01": 1.0 / np.percentile(ipi, 0.01),
            }

            axes[1].hist(ipi, bins=np.arange(0, 1, 0.025), alpha=0.7)
            axes[1].axvline(
                np.mean(ipi),
                color="r",
                linestyle="--",
                label=f"Mean: {np.mean(ipi):.3f}s ({breathing_rate * 60:.1f} BPM)",
            )
            axes[1].set_title("Histogram of Inter-Peak Intervals")
            axes[1].set_xlabel("Interval (s)")
            axes[1].set_ylabel("Count")
            axes[1].legend()

            fig.tight_layout()

            context.update(metrics)
            min_max_breathing_rate = (2, 10)  # in Hz
            if min_max_breathing_rate[0] <= breathing_rate <= min_max_breathing_rate[1]:
                return self.pass_test(metrics, f"Breathing rate is {breathing_rate} Hz", context=context)
            else:
                return self.warn_test(
                    metrics,
                    f"Breathing rate is {breathing_rate} Hz. Expected between {min_max_breathing_rate[0]} and {min_max_breathing_rate[1]} Hz",
                    context=context,
                )

        else:
            return self.fail_test(
                {"num_peaks": len(peaks)}, "Failed to detect sufficient peaks in the breathing signal", context=context
            )

    # Checks calibrated in issue #111
    # (https://github.com/AllenNeuralDynamics/contraqctor/issues/111)
    _ARTIFACT_PADDING_S = 2.0

    def _uniform(self) -> np.ndarray:
        """Raw signal linearly interpolated onto a uniform grid at ``fs``."""
        if "uniform" not in self._cache:
            t = np.asarray(self.data.index.values, dtype=float)
            x = np.asarray(self.data.values, dtype=float)
            self._cache["uniform"] = np.interp(np.arange(t[0], t[-1], 1.0 / self.fs), t, x)
        return self._cache["uniform"]

    def test_amplitude(self):
        """Checks that the sensor signal actually moves (catches dead, flat or disconnected sensors).

        The signal is cut into 1-second pieces; for each piece we measure how far the signal
        swings (the spread between its 5th and 95th percentile, in raw ADC counts) and average
        those swings. A working sensor swings by tens to thousands of counts with each breath;
        a dead one barely moves. Defaults come from issue #111.
        """
        x = self._uniform()
        block = max(1, int(round(self.fs)))
        n = len(x) // block
        if n == 0:
            amplitude = float(np.ptp(np.percentile(x, [5, 95]))) if len(x) else 0.0
        else:
            lo, hi = np.percentile(x[: n * block].reshape(n, block), [5, 95], axis=1)
            amplitude = float(np.mean(hi - lo))
        if amplitude < self.amplitude_fail_thr:
            return self.fail_test(
                amplitude,
                f"The signal barely changes (swing of {amplitude:.1f} counts, minimum {self.amplitude_fail_thr}). "
                "The sensor is probably dead, disconnected or not near the animal.",
            )
        if amplitude < self.amplitude_warn_thr:
            return self.warn_test(
                amplitude,
                f"The signal is weak (swing of {amplitude:.1f} counts, expected at least {self.amplitude_warn_thr}). "
                "Check the sensor placement and connection.",
            )
        return self.pass_test(amplitude, f"The signal swings by {amplitude:.1f} counts, as expected.")

    def test_artifacts(self):
        """Checks how much of the recording is ruined by large spikes.

        After removing slow drift and high-frequency noise, any point more than
        ``artifact_z_thr`` standard deviations from the mean is a spike; a couple of seconds
        around each spike are also marked as affected. Warns if too much of the recording is
        affected. Defaults come from issue #111.
        """
        x = self._uniform()
        b, a = butter(2, [1.0, min(40.0, 0.45 * self.fs)], "bandpass", fs=self.fs)
        y = filtfilt(b, a, x) if len(x) > 3 * max(len(a), len(b)) else x - np.mean(x)
        sd = np.std(y)
        mask = np.abs(y - np.mean(y)) > self.artifact_z_thr * sd if sd > 0 else np.zeros(len(y), dtype=bool)
        pad = int(round(self._ARTIFACT_PADDING_S * self.fs))
        if mask.any() and pad > 0:
            mask = np.convolve(mask.astype(int), np.ones(2 * pad + 1, dtype=int), mode="same") > 0
        edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
        metrics = {
            "artifact_count": int(np.sum(edges == 1)),
            "artifact_time_fraction": float(np.mean(mask)) if len(mask) else 0.0,
        }
        frac = metrics["artifact_time_fraction"]
        if frac > self.artifact_time_warn_thr:
            return self.warn_test(
                metrics,
                f"Large spikes affect {frac:.1%} of the recording (more than {self.artifact_time_warn_thr:.0%}). "
                "Check for loose cables or the animal disturbing the sensor.",
                context=metrics,
            )
        return self.pass_test(
            metrics,
            f"{metrics['artifact_count']} large spike(s), affecting {frac:.1%} of the recording.",
            context=metrics,
        )
