"""Repair of camera ``ReferenceTime`` values corrupted by a Harp clock-read race.

ATxmega Harp devices read the 16-bit microsecond counter (32 us ticks, 0-31249) one byte
at a time. If the clock-sync interrupt fires between the two bytes, the high byte reads
``0xFF``: a single timestamp lands ~1.09 s in the future while its seconds and low byte
stay intact. The true value is recovered by picking the high byte that places the sample
between its neighbours.
"""

import dataclasses

import numpy as np
import pandas as pd

from ..contract.camera import Camera, CameraData

_TICK_S = 32e-6
_TICKS_PER_SECOND = 31250


def _repair_timestamps(timestamps: np.ndarray, min_jump_s: float) -> np.ndarray:
    """Return a copy of ``timestamps`` with single-sample forward spikes decoded or interpolated."""
    t = np.array(timestamps, dtype=float, copy=True)
    if t.size < 3:
        return t
    center = t[1:-1]
    spikes = np.flatnonzero((center - t[:-2] > min_jump_s) & (center - t[2:] > min_jump_s)) + 1
    for i in spikes:
        prev, nxt = t[i - 1], t[i + 1]
        midpoint = 0.5 * (prev + nxt)
        ticks = int(round(t[i] / _TICK_S))
        best = None
        for seconds in {int(prev), int(nxt)}:
            micro = ticks - seconds * _TICKS_PER_SECOND
            if not _TICKS_PER_SECOND <= micro <= 0xFFFF:
                continue
            for high in range((_TICKS_PER_SECOND >> 8) + 1):
                candidate = (seconds * _TICKS_PER_SECOND + (high << 8 | micro & 0xFF)) * _TICK_S
                if prev < candidate < nxt and (best is None or abs(candidate - midpoint) < abs(best - midpoint)):
                    best = candidate
        t[i] = midpoint if best is None else best
    return t


def repair_reference_time(metadata: pd.DataFrame, min_jump_s: float = 0.5) -> pd.DataFrame:
    """Return a copy of camera metadata with corrupted ``ReferenceTime`` values repaired.

    Works on the raw ``metadata.csv`` (``ReferenceTime`` as a column) or on the metadata
    loaded by `Camera` (``ReferenceTime`` as the index). Samples that do not match the
    corruption pattern are replaced by the midpoint of their neighbours.

    Args:
        metadata: Camera metadata.
        min_jump_s: Minimum jump above both neighbours for a sample to be treated as corrupted.

    Returns:
        A repaired copy of ``metadata``.

    Examples:
        ```python
        import pandas as pd
        from contraqctor.repair.camera import repair_reference_time

        metadata = repair_reference_time(pd.read_csv("behavior-videos/SideCamera/metadata.csv"))
        ```
    """
    repaired = metadata.copy()
    if repaired.index.name == "ReferenceTime":
        repaired.index = pd.Index(_repair_timestamps(repaired.index.to_numpy(), min_jump_s), name="ReferenceTime")
    else:
        repaired["ReferenceTime"] = _repair_timestamps(repaired["ReferenceTime"].to_numpy(), min_jump_s)
    return repaired


def repair_camera(camera: Camera, min_jump_s: float = 0.5) -> CameraData:
    """Return the data of a loaded `Camera` with corrupted ``ReferenceTime`` values repaired.

    Args:
        camera: A loaded `Camera` data stream.
        min_jump_s: Minimum jump above both neighbours for a sample to be treated as corrupted.

    Returns:
        A new `CameraData` with repaired metadata. The camera itself is not modified.

    Examples:
        ```python
        from contraqctor.contract.camera import Camera
        from contraqctor.repair.camera import repair_camera

        camera_data = repair_camera(Camera("behavior-videos/SideCamera").load())
        ```
    """
    return dataclasses.replace(camera.data, metadata=repair_reference_time(camera.data.metadata, min_jump_s))
