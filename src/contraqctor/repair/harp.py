"""Repair of Harp timestamps corrupted by a non-atomic read of the device clock.

On ATxmega-based Harp devices, the core stamps events by reading the 16-bit tick
counter ``TCC1_CNT`` (32 us resolution, range 0-31249) without disabling interrupts.
The ATxmega accesses 16-bit peripheral registers one byte at a time through a
``TEMP`` byte shared by all 16-bit registers of the timer. If the high-priority
clock-synchronization ISR preempts the read between the two bytes, it writes
``TCC1_CNT = 31231`` and leaves ``0xFF`` in ``TEMP``. The interrupted read then
returns ``0xFF`` as the high byte, while the low byte and the seconds are correct.

The corrupted event therefore carries a microsecond field of ``0xFFLL`` (>= 31250,
an out-of-range value), and the timestamp lands ~1.09 s in the future. The very
next event looks like the clock going backwards. Each glitch affects a single
sample and is fully recoverable:

* the seconds and the low byte of the microsecond field are intact;
* the true value lies between the neighbouring samples, which pins down the
  missing high byte.
"""

import typing as t
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

HARP_TICK_S: float = 32e-6
"""Resolution of the Harp microsecond field, in seconds."""

HARP_TICKS_PER_SECOND: int = 31250
"""Number of ticks in one second of the Harp clock. Valid microsecond fields are below this value."""

RepairMethod = t.Literal["decoded", "interpolated"]


@dataclass(frozen=True)
class TimestampRepair:
    """Record of a single repaired timestamp.

    Attributes:
        index: Position of the repaired sample in the input array.
        original: The corrupted timestamp, in seconds.
        repaired: The repaired timestamp, in seconds.
        method: ``"decoded"`` if the true value was rebuilt from the intact seconds and low
            byte of the corrupted value; ``"interpolated"`` if it did not match the known
            corruption pattern and the midpoint of its neighbours was used instead.
    """

    index: int
    original: float
    repaired: float
    method: RepairMethod


def find_timestamp_spikes(timestamps: npt.ArrayLike, min_jump_s: float = 0.5) -> npt.NDArray[np.intp]:
    """Find samples that sit far above both of their neighbours.

    This is the signature of a corrupted Harp timestamp: one sample jumps forward in time and
    the next one returns to the expected value. Note that a naive check for samples where
    ``np.diff(timestamps) < 0`` flags the sample *after* the corrupted one.

    Args:
        timestamps: Monotonic timestamps, in seconds.
        min_jump_s: Minimum jump, relative to both neighbours, for a sample to be flagged.
            Corrupted samples jump by ~1.09 s; the default leaves room for any normal jitter.

    Returns:
        Indices of the corrupted samples. The first and last samples are never flagged since
        they lack one neighbour.

    Examples:
        ```python
        import numpy as np
        from contraqctor.repair.harp import find_timestamp_spikes

        t = np.array([0.9910, 2.0971, 1.0077, 1.0160])
        find_timestamp_spikes(t)  # array([1])
        ```
    """
    timestamps = np.asarray(timestamps, dtype=float)
    if timestamps.size < 3:
        return np.array([], dtype=np.intp)
    center = timestamps[1:-1]
    is_spike = ((center - timestamps[:-2]) > min_jump_s) & ((center - timestamps[2:]) > min_jump_s)
    return np.flatnonzero(is_spike) + 1


def decode_corrupted_timestamp(corrupted: float, previous: float, following: float) -> t.Optional[float]:
    """Rebuild the true value of a corrupted Harp timestamp.

    Keeps the intact seconds and low byte of the microsecond field, and searches for the
    high byte that places the timestamp between its neighbours. If more than one candidate
    fits, the one closest to the midpoint of the neighbours is returned.

    Args:
        corrupted: The corrupted timestamp, in seconds.
        previous: The timestamp of the preceding sample, in seconds.
        following: The timestamp of the following sample, in seconds.

    Returns:
        The decoded timestamp in seconds, or ``None`` if the value does not match the known
        corruption pattern (i.e. no out-of-range microsecond field can explain it).
    """
    corrupted_ticks = int(round(corrupted / HARP_TICK_S))
    midpoint = 0.5 * (previous + following)
    best: t.Optional[float] = None
    for seconds in {int(np.floor(previous)), int(np.floor(following))}:
        micro = corrupted_ticks - seconds * HARP_TICKS_PER_SECOND
        if not (HARP_TICKS_PER_SECOND <= micro <= 0xFFFF):
            continue
        low_byte = micro & 0xFF
        for high_byte in range((HARP_TICKS_PER_SECOND >> 8) + 1):
            candidate = (seconds * HARP_TICKS_PER_SECOND + ((high_byte << 8) | low_byte)) * HARP_TICK_S
            if previous < candidate < following and (best is None or abs(candidate - midpoint) < abs(best - midpoint)):
                best = candidate
    return best


def repair_harp_timestamps(
    timestamps: npt.ArrayLike, min_jump_s: float = 0.5
) -> t.Tuple[npt.NDArray[np.float64], t.List[TimestampRepair]]:
    """Detect and repair Harp timestamps corrupted by the non-atomic clock read.

    Args:
        timestamps: Harp timestamps, in seconds, expected to be strictly increasing.
        min_jump_s: Minimum jump, relative to both neighbours, for a sample to be considered
            corrupted. See `find_timestamp_spikes`.

    Returns:
        A tuple with a repaired copy of the timestamps and a list of `TimestampRepair`,
        one per repaired sample. The input is not modified.

    Examples:
        ```python
        import numpy as np
        from contraqctor.repair.harp import repair_harp_timestamps

        # 787718 s + 0xFFFF ticks: the sample should have been 787718 s + 0x79FF ticks
        t = np.array([787718.982752, 787718.991072, 787720.097120, 787719.007712, 787719.016032])
        repaired, repairs = repair_harp_timestamps(t)
        repairs[0].repaired  # 787718.999392
        ```
    """
    repaired = np.array(timestamps, dtype=float, copy=True)
    repairs: t.List[TimestampRepair] = []
    for index in find_timestamp_spikes(repaired, min_jump_s=min_jump_s):
        previous, corrupted, following = repaired[index - 1], repaired[index], repaired[index + 1]
        value = decode_corrupted_timestamp(corrupted, previous, following)
        method: RepairMethod = "decoded"
        if value is None:
            value, method = 0.5 * (previous + following), "interpolated"
        repaired[index] = value
        repairs.append(TimestampRepair(index=int(index), original=corrupted, repaired=value, method=method))
    return repaired, repairs
