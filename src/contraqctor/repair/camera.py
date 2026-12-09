import dataclasses
import typing as t

import pandas as pd

from ..contract.camera import Camera, CameraData
from .harp import TimestampRepair, repair_harp_timestamps


def repair_camera_metadata(
    metadata: pd.DataFrame, min_jump_s: float = 0.5
) -> t.Tuple[pd.DataFrame, t.List[TimestampRepair]]:
    """Repair corrupted Harp ``ReferenceTime`` values in camera metadata.

    ``ReferenceTime`` is the Harp timestamp of the camera trigger event, and is subject to the
    corruption described in `contraqctor.repair.harp`. Accepts metadata with ``ReferenceTime``
    either as the index (as loaded by `contraqctor.contract.camera.Camera`) or as a column.

    Args:
        metadata: Camera metadata as defined by the AIND behavior-videos file standard.
        min_jump_s: Minimum jump, relative to both neighbours, for a sample to be considered
            corrupted. See `contraqctor.repair.harp.find_timestamp_spikes`.

    Returns:
        A tuple with a repaired copy of the metadata and the list of repairs. The input is not
        modified.

    Raises:
        KeyError: If ``ReferenceTime`` is neither the index nor a column of ``metadata``.

    Examples:
        ```python
        import pandas as pd
        from contraqctor.repair.camera import repair_camera_metadata

        metadata = pd.read_csv("behavior-videos/SideCamera/metadata.csv")
        repaired, repairs = repair_camera_metadata(metadata)
        for r in repairs:
            print(f"row {r.index}: {r.original:.6f} -> {r.repaired:.6f} ({r.method})")
        ```
    """
    repaired = metadata.copy()
    if repaired.index.name == "ReferenceTime":
        times, repairs = repair_harp_timestamps(repaired.index.to_numpy(), min_jump_s=min_jump_s)
        repaired.index = pd.Index(times, name="ReferenceTime")
    elif "ReferenceTime" in repaired.columns:
        times, repairs = repair_harp_timestamps(repaired["ReferenceTime"].to_numpy(), min_jump_s=min_jump_s)
        repaired["ReferenceTime"] = times
    else:
        raise KeyError("Metadata has no 'ReferenceTime' index or column.")
    return repaired, repairs


def repair_camera(camera: Camera, min_jump_s: float = 0.5) -> t.Tuple[CameraData, t.List[TimestampRepair]]:
    """Repair corrupted Harp timestamps in a loaded camera data stream.

    Args:
        camera: A `contraqctor.contract.camera.Camera` data stream with loaded data.
        min_jump_s: Minimum jump, relative to both neighbours, for a sample to be considered
            corrupted. See `contraqctor.repair.harp.find_timestamp_spikes`.

    Returns:
        A tuple with a new `CameraData` holding the repaired metadata, and the list of repairs.
        The data stream itself is not modified.

    Examples:
        ```python
        from contraqctor.contract.camera import Camera, CameraParams
        from contraqctor.repair.camera import repair_camera

        camera = Camera("SideCamera", reader_params=CameraParams(path="behavior-videos/SideCamera")).load()
        camera_data, repairs = repair_camera(camera)
        ```
    """
    metadata, repairs = repair_camera_metadata(camera.data.metadata, min_jump_s=min_jump_s)
    return dataclasses.replace(camera.data, metadata=metadata), repairs
