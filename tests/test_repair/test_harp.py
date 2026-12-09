import numpy as np
import pytest

from contraqctor.repair.harp import (
    HARP_TICK_S,
    HARP_TICKS_PER_SECOND,
    TimestampRepair,
    decode_corrupted_timestamp,
    find_timestamp_spikes,
    repair_harp_timestamps,
)


def _t(seconds: int, ticks: int) -> float:
    return (seconds * HARP_TICKS_PER_SECOND + ticks) * HARP_TICK_S


# Real sequences from AIND behavior sessions (Camera0 ReferenceTime), around the corrupted sample.
# 863698_2026-10-14_21-06-01: true tick 0x79FF reported as 0xFFFF
CASE_FFFF = (
    np.array([_t(787718, 30711), _t(787718, 30971), _t(787718, 0xFFFF), _t(787719, 241), _t(787719, 501)]),
    _t(787718, 0x79FF),
)
# 863680_2026-10-23_19-13-03: true tick 0x7A00 reported as 0xFF00
CASE_FF00 = (
    np.array([_t(1558814, 30711), _t(1558814, 30971), _t(1558814, 0xFF00), _t(1558815, 241), _t(1558815, 501)]),
    _t(1558814, 0x7A00),
)


def _regular(n: int = 1000, start_s: int = 1000, period_ticks: int = 260) -> np.ndarray:
    return (start_s * HARP_TICKS_PER_SECOND + np.arange(n) * period_ticks) * HARP_TICK_S


class TestFindTimestampSpikes:
    def test_clean_data_has_no_spikes(self):
        assert find_timestamp_spikes(_regular()).size == 0

    @pytest.mark.parametrize("case", [CASE_FFFF, CASE_FF00])
    def test_flags_the_corrupted_sample_not_the_next(self, case):
        timestamps, _ = case
        np.testing.assert_array_equal(find_timestamp_spikes(timestamps), [2])

    def test_short_input(self):
        assert find_timestamp_spikes([1.0, 2.0]).size == 0

    def test_does_not_flag_gaps(self):
        timestamps = _regular()
        timestamps[500:] += 5.0  # e.g. acquisition paused; not a spike
        assert find_timestamp_spikes(timestamps).size == 0


class TestDecodeCorruptedTimestamp:
    @pytest.mark.parametrize("case", [CASE_FFFF, CASE_FF00])
    def test_recovers_exact_value(self, case):
        timestamps, expected = case
        decoded = decode_corrupted_timestamp(timestamps[2], timestamps[1], timestamps[3])
        assert decoded == pytest.approx(expected, abs=1e-9)

    def test_unknown_pattern_returns_none(self):
        # A spike that is not an out-of-range microsecond field
        assert decode_corrupted_timestamp(_t(100, 100), _t(10, 0), _t(10, 300)) is None


class TestRepairHarpTimestamps:
    @pytest.mark.parametrize("case", [CASE_FFFF, CASE_FF00])
    def test_repairs_real_cases(self, case):
        timestamps, expected = case
        repaired, repairs = repair_harp_timestamps(timestamps)
        assert len(repairs) == 1
        assert repairs[0] == TimestampRepair(
            index=2, original=timestamps[2], repaired=pytest.approx(expected, abs=1e-9), method="decoded"
        )
        assert np.all(np.diff(repaired) > 0)

    def test_does_not_modify_input(self):
        timestamps, _ = CASE_FFFF
        original = timestamps.copy()
        repair_harp_timestamps(timestamps)
        np.testing.assert_array_equal(timestamps, original)

    def test_clean_data_is_unchanged(self):
        timestamps = _regular()
        repaired, repairs = repair_harp_timestamps(timestamps)
        assert repairs == []
        np.testing.assert_array_equal(repaired, timestamps)

    def test_multiple_glitches(self):
        timestamps = _regular(n=2000, start_s=500)
        expected = timestamps.copy()
        for index in (300, 1500):
            seconds, ticks = divmod(int(round(timestamps[index] / HARP_TICK_S)), HARP_TICKS_PER_SECOND)
            timestamps[index] = _t(seconds, 0xFF00 | (ticks & 0xFF))
        repaired, repairs = repair_harp_timestamps(timestamps)
        assert [r.index for r in repairs] == [300, 1500]
        np.testing.assert_allclose(repaired, expected, atol=1e-9)

    def test_falls_back_to_interpolation(self):
        timestamps = _regular(n=10)
        timestamps[5] += 100.0  # spike that does not match the corruption pattern
        repaired, repairs = repair_harp_timestamps(timestamps)
        assert repairs[0].method == "interpolated"
        assert repaired[5] == pytest.approx(0.5 * (timestamps[4] + timestamps[6]))
