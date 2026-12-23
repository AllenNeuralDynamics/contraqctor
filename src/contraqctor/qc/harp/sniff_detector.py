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
        snr_fail_thr_db: float = 15.0,
        snr_warn_thr_db: float = 22.0,
        snr_cap_db: float = 60.0,
        breathing_rate_fail_thr: float = 11.0,
        breathing_rate_warn_range: tuple[float, float] = (2.0, 10.0),
        out_of_band_range: tuple[float, float] = (2.0, 15.0),
        out_of_band_fail_thr: float = 0.20,
        out_of_band_warn_thr: float = 0.10,
        alternation_break_fail_thr: float = 0.05,
        alternation_break_warn_thr: float = 0.01,
        amplitude_cv_warn_thr: float = 1.0,
        artifact_z_thr: float = 8.0,
        artifact_padding_s: float = 2.0,
        artifact_time_warn_thr: float = 0.10,
        window_s: float = 30.0,
        window_out_of_band_thr: float = 0.10,
        window_alternation_break_thr: float = 0.05,
        good_time_fail_thr: float = 0.2,
        good_time_warn_thr: float = 0.5,
    ):
        """Initialize the Sniff Detector test suite.

        Args:
            harp_device: The Harp Sniff Detector device to test.
            quantization_ratio_thr: Threshold for the quantization ratio test. Defaults to 0.1.
            clustering_thr: Threshold for the clustering ratio test. Defaults to 0.05.
            clipping_thr: Threshold for the clipping detection test. Defaults to 0.05.
            sudden_jumps_thr: Threshold for the sudden jumps detection test. Defaults to 0.001.
            notch_filter_freq: Frequency (Hz) for the notch filter. Defaults to 50.
            amplitude_fail_thr: Fail if the mean 1 s block 5-95th percentile range of the raw
                signal (ADC counts) is below this value. Defaults to 10.
            amplitude_warn_thr: Warn if the amplitude is below this value. Defaults to 20.
            snr_fail_thr_db: Fail if the (capped) SNR in dB is below this value. Defaults to 15.
            snr_warn_thr_db: Warn if the (capped) SNR in dB is below this value. Defaults to 22.
            snr_cap_db: SNR values are capped at this value (flat/quantised signals produce
                absurd SNRs). Defaults to 60.
            breathing_rate_fail_thr: Fail if the mean breathing rate (Hz) is above this value
                (dead sensors pick up noise at high rates). Defaults to 11.
            breathing_rate_warn_range: Warn if the mean breathing rate (Hz) is outside this
                range. Defaults to (2, 10).
            out_of_band_range: Range (Hz) of plausible instantaneous breathing rates. Defaults to (2, 15).
            out_of_band_fail_thr: Fail if the out-of-band breath fraction is above this value. Defaults to 0.20.
            out_of_band_warn_thr: Warn if the out-of-band breath fraction is above this value. Defaults to 0.10.
            alternation_break_fail_thr: Fail if the alternation-break fraction is above this value. Defaults to 0.05.
            alternation_break_warn_thr: Warn if the alternation-break fraction is above this value. Defaults to 0.01.
            amplitude_cv_warn_thr: Warn if the CV of the per-block amplitudes is above this value. Defaults to 1.0.
            artifact_z_thr: |z| threshold (on the filtered, z-scored signal) defining artifacts. Defaults to 8.
            artifact_padding_s: Padding (s) added on each side of an artifact. Defaults to 2.
            artifact_time_warn_thr: Warn if artifacts cover more than this fraction of time. Defaults to 0.10.
            window_s: Window length (s) for the rolling-window quality test. Defaults to 30.
            window_out_of_band_thr: Max out-of-band fraction for a window to be good. Defaults to 0.10.
            window_alternation_break_thr: Max alternation-break fraction for a window to be good. Defaults to 0.05.
            good_time_fail_thr: Fail if the fraction of good time is below this value. Defaults to 0.2.
            good_time_warn_thr: Warn if the fraction of good time is below this value. Defaults to 0.5.

        Default thresholds for the amplitude, SNR, breathing-event, artifact and rolling-window
        metrics were calibrated on ~4.2k VR-foraging sessions (raw ``RawVoltage`` register); see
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
        self.snr_fail_thr_db = snr_fail_thr_db
        self.snr_warn_thr_db = snr_warn_thr_db
        self.snr_cap_db = snr_cap_db
        self.breathing_rate_fail_thr = breathing_rate_fail_thr
        self.breathing_rate_warn_range = breathing_rate_warn_range
        self.out_of_band_range = out_of_band_range
        self.out_of_band_fail_thr = out_of_band_fail_thr
        self.out_of_band_warn_thr = out_of_band_warn_thr
        self.alternation_break_fail_thr = alternation_break_fail_thr
        self.alternation_break_warn_thr = alternation_break_warn_thr
        self.amplitude_cv_warn_thr = amplitude_cv_warn_thr
        self.artifact_z_thr = artifact_z_thr
        self.artifact_padding_s = artifact_padding_s
        self.artifact_time_warn_thr = artifact_time_warn_thr
        self.window_s = window_s
        self.window_out_of_band_thr = window_out_of_band_thr
        self.window_alternation_break_thr = window_alternation_break_thr
        self.good_time_fail_thr = good_time_fail_thr
        self.good_time_warn_thr = good_time_warn_thr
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

    # ------------------------------------------------------------------
    # Metrics from issue #111
    # (https://github.com/AllenNeuralDynamics/contraqctor/issues/111)
    # ------------------------------------------------------------------

    def _uniform(self) -> tuple[np.ndarray, np.ndarray]:
        """Raw signal linearly interpolated onto a uniform grid at ``fs``."""
        if "uniform" not in self._cache:
            t = np.asarray(self.data.index.values, dtype=float)
            x = np.asarray(self.data.values, dtype=float)
            t_u = np.arange(t[0], t[-1], 1.0 / self.fs)
            self._cache["uniform"] = (t_u, np.interp(t_u, t, x))
        return self._cache["uniform"]

    @staticmethod
    def _block_amplitudes(x: np.ndarray, block: int) -> np.ndarray:
        """5th-95th percentile range of ``x`` over consecutive non-overlapping blocks."""
        n = len(x) // block
        if n == 0:
            return np.array([np.ptp(np.percentile(x, [5, 95]))]) if len(x) else np.array([0.0])
        lo, hi = np.percentile(x[: n * block].reshape(n, block), [5, 95], axis=1)
        return hi - lo

    def _amplitudes(self) -> np.ndarray:
        if "amplitudes" not in self._cache:
            _, x = self._uniform()
            self._cache["amplitudes"] = self._block_amplitudes(x, max(1, int(round(self.fs))))
        return self._cache["amplitudes"]

    def _zscored(self) -> np.ndarray:
        """2nd-order Butterworth band-pass (1-40 Hz, filtfilt), z-scored."""
        if "z" not in self._cache:
            _, x = self._uniform()
            high = min(40.0, 0.45 * self.fs)
            b, a = butter(2, [1.0, high], "bandpass", fs=self.fs)
            y = filtfilt(b, a, x) if len(x) > 3 * max(len(a), len(b)) else x - np.mean(x)
            sd = np.std(y)
            self._cache["z"] = (y - np.mean(y)) / sd if sd > 0 else np.zeros_like(y)
        return self._cache["z"]

    def _events(self) -> tuple[np.ndarray, np.ndarray]:
        """Inhale (peak) and exhale (trough) sample indices with relative prominence."""
        if "events" not in self._cache:
            z = self._zscored()
            win = max(1, int(round(1.5 * self.fs)))
            roll = pd.Series(z).rolling(win, center=True, min_periods=1)
            local_range = (roll.quantile(0.95) - roll.quantile(0.05)).to_numpy()
            prominence = 0.2 * local_range
            distance = max(1, int(round(0.05 * self.fs)))
            if np.all(prominence <= 0):
                empty = np.array([], dtype=int)
                self._cache["events"] = (empty, empty)
            else:
                inh, _ = find_peaks(z, distance=distance, prominence=(prominence, None))
                exh, _ = find_peaks(-z, distance=distance, prominence=(prominence, None))
                self._cache["events"] = (inh, exh)
        return self._cache["events"]

    def _event_metrics(self, inh_t: np.ndarray, exh_t: np.ndarray) -> dict:
        lo, hi = self.out_of_band_range
        rates = 1.0 / np.diff(inh_t) if len(inh_t) >= 2 else np.array([])
        kinds = np.concatenate([np.ones(len(inh_t)), np.zeros(len(exh_t))])
        order = np.argsort(np.concatenate([inh_t, exh_t]), kind="stable")
        kinds = kinds[order]
        n_events = len(kinds)
        return {
            "num_breaths": int(len(inh_t)),
            "mean_breathing_rate_hz": float(np.mean(rates)) if len(rates) else float("nan"),
            "out_of_band_fraction": float(np.mean((rates < lo) | (rates > hi))) if len(rates) else float("nan"),
            "alternation_break_fraction": float(np.sum(kinds[1:] == kinds[:-1]) / n_events)
            if n_events
            else float("nan"),
            "rate_cv": float(np.std(rates) / np.mean(rates)) if len(rates) else float("nan"),
        }

    def test_amplitude(self):
        """Tests the raw-signal amplitude and SNR (issue #111, metrics 1-2).

        Amplitude is the mean over 1 s blocks of the 5th-95th percentile range of the raw
        signal (ADC counts); this was the best separator of dead/disconnected sensors.
        SNR (dB, capped) is ``20*log10(amplitude / noise)`` with ``noise`` a robust std of
        the sample-to-sample differences.
        """
        _, x = self._uniform()
        amplitude = float(np.mean(self._amplitudes()))
        step = np.diff(x)
        noise = 1.4826 * np.median(np.abs(step - np.median(step))) / np.sqrt(2) if len(step) else 0.0
        if amplitude <= 0:
            snr = 0.0
        elif noise <= 0:
            snr = self.snr_cap_db
        else:
            snr = float(min(self.snr_cap_db, 20 * np.log10(amplitude / noise)))
        metrics = {"amplitude": amplitude, "noise": float(noise), "snr_db": snr}

        if amplitude < self.amplitude_fail_thr:
            return self.fail_test(
                metrics, f"Amplitude {amplitude:.1f} < {self.amplitude_fail_thr} counts (dead sensor?)", context=metrics
            )
        if snr < self.snr_fail_thr_db:
            return self.fail_test(metrics, f"SNR {snr:.1f} dB < {self.snr_fail_thr_db} dB", context=metrics)
        warnings = []
        if amplitude < self.amplitude_warn_thr:
            warnings.append(f"amplitude {amplitude:.1f} < {self.amplitude_warn_thr} counts")
        if snr < self.snr_warn_thr_db:
            warnings.append(f"SNR {snr:.1f} dB < {self.snr_warn_thr_db} dB")
        if warnings:
            return self.warn_test(metrics, "Low signal: " + "; ".join(warnings), context=metrics)
        return self.pass_test(metrics, f"Amplitude {amplitude:.1f} counts, SNR {snr:.1f} dB", context=metrics)

    def test_breathing_events(self):
        """Tests breathing-event consistency (issue #111, metric 3).

        Inhale peaks / exhale troughs are detected on a 1-40 Hz band-passed, z-scored copy
        with a prominence relative to the local (1.5 s) 5-95th percentile range. Reports
        mean breathing rate, out-of-band fraction, alternation-break fraction, rate CV and
        amplitude CV.
        """
        t_u, _ = self._uniform()
        inh, exh = self._events()
        metrics = self._event_metrics(t_u[inh], t_u[exh])
        amps = self._amplitudes()
        metrics["amplitude_cv"] = float(np.std(amps) / np.mean(amps)) if np.mean(amps) > 0 else float("nan")

        if metrics["num_breaths"] < 2:
            return self.fail_test(metrics, "Failed to detect sufficient breaths in the signal", context=metrics)

        rate = metrics["mean_breathing_rate_hz"]
        oob = metrics["out_of_band_fraction"]
        alt = metrics["alternation_break_fraction"]
        fails = []
        if rate > self.breathing_rate_fail_thr:
            fails.append(f"mean breathing rate {rate:.2f} Hz > {self.breathing_rate_fail_thr} Hz")
        if oob > self.out_of_band_fail_thr:
            fails.append(f"out-of-band fraction {oob:.3f} > {self.out_of_band_fail_thr}")
        if alt > self.alternation_break_fail_thr:
            fails.append(f"alternation-break fraction {alt:.3f} > {self.alternation_break_fail_thr}")
        if fails:
            return self.fail_test(metrics, "Inconsistent breathing events: " + "; ".join(fails), context=metrics)

        warns = []
        lo, hi = self.breathing_rate_warn_range
        if not lo <= rate <= hi:
            warns.append(f"mean breathing rate {rate:.2f} Hz outside [{lo}, {hi}] Hz")
        if oob > self.out_of_band_warn_thr:
            warns.append(f"out-of-band fraction {oob:.3f} > {self.out_of_band_warn_thr}")
        if alt > self.alternation_break_warn_thr:
            warns.append(f"alternation-break fraction {alt:.3f} > {self.alternation_break_warn_thr}")
        if metrics["amplitude_cv"] > self.amplitude_cv_warn_thr:
            warns.append(f"amplitude CV {metrics['amplitude_cv']:.2f} > {self.amplitude_cv_warn_thr}")
        if warns:
            return self.warn_test(metrics, "; ".join(warns), context=metrics)
        return self.pass_test(metrics, f"Breathing events consistent ({rate:.2f} Hz)", context=metrics)

    def test_artifacts(self):
        """Tests for large artifacts (issue #111, metric 4).

        Artifacts are stretches where the filtered, z-scored signal exceeds ``artifact_z_thr``,
        padded by ``artifact_padding_s`` on each side. Reports their count and time fraction.
        """
        z = self._zscored()
        mask = np.abs(z) > self.artifact_z_thr
        pad = int(round(self.artifact_padding_s * self.fs))
        if mask.any() and pad > 0:
            mask = np.convolve(mask.astype(int), np.ones(2 * pad + 1, dtype=int), mode="same") > 0
        edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
        metrics = {
            "artifact_count": int(np.sum(edges == 1)),
            "artifact_time_fraction": float(np.mean(mask)) if len(mask) else 0.0,
        }
        if metrics["artifact_time_fraction"] > self.artifact_time_warn_thr:
            return self.warn_test(
                metrics,
                f"Artifacts cover {metrics['artifact_time_fraction']:.1%} of the recording "
                f"(> {self.artifact_time_warn_thr:.0%})",
                context=metrics,
            )
        return self.pass_test(metrics, f"{metrics['artifact_count']} artifact(s) detected", context=metrics)

    def test_rolling_window_quality(self):
        """Tests the fraction of good time over rolling windows (issue #111, metric 5).

        The recording is split into ``window_s`` windows. A window is good if its amplitude
        is at least ``amplitude_warn_thr``, its out-of-band and alternation-break fractions are
        within ``window_out_of_band_thr`` / ``window_alternation_break_thr`` and it contains at
        least one breath. Reports the good-time fraction and the longest good run (s).
        """
        t_u, x = self._uniform()
        inh, exh = self._events()
        n = max(1, int(round(self.window_s * self.fs)))
        block = max(1, int(round(self.fs)))
        n_windows = max(1, int(np.ceil(len(x) / n)))
        good = np.zeros(n_windows, dtype=bool)
        durations = np.zeros(n_windows)
        for i in range(n_windows):
            s, e = i * n, min((i + 1) * n, len(x))
            durations[i] = (e - s) / self.fs
            if e <= s:
                continue
            amp = float(np.mean(self._block_amplitudes(x[s:e], block)))
            w_inh = inh[(inh >= s) & (inh < e)]
            w_exh = exh[(exh >= s) & (exh < e)]
            m = self._event_metrics(t_u[w_inh], t_u[w_exh])
            oob = m["out_of_band_fraction"]
            alt = m["alternation_break_fraction"]
            good[i] = (
                amp >= self.amplitude_warn_thr
                and len(w_inh) >= 1
                and (np.isnan(oob) or oob <= self.window_out_of_band_thr)
                and (np.isnan(alt) or alt <= self.window_alternation_break_thr)
            )
        total = durations.sum()
        longest = run = 0.0
        for g, d in zip(good, durations):
            run = run + d if g else 0.0
            longest = max(longest, run)
        frac = float(durations[good].sum() / total) if total > 0 else 0.0
        metrics = {"good_time_fraction": frac, "longest_good_run_s": float(longest), "num_windows": int(n_windows)}
        if frac < self.good_time_fail_thr:
            return self.fail_test(
                metrics, f"Good-time fraction {frac:.2f} < {self.good_time_fail_thr}", context=metrics
            )
        if frac < self.good_time_warn_thr:
            return self.warn_test(
                metrics, f"Good-time fraction {frac:.2f} < {self.good_time_warn_thr}", context=metrics
            )
        return self.pass_test(metrics, f"Good-time fraction {frac:.2f}", context=metrics)
