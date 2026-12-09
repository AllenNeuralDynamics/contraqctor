from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from contraqctor.contract.camera import CameraData
from contraqctor.repair.camera import repair_camera, repair_reference_time

TICK_S = 32e-6
SECONDS = 787718 * 31250
TRUE = [30711, 30971, 31231, 31491, 31751]


def _metadata(ticks) -> pd.DataFrame:
    ticks = np.asarray(ticks)
    return pd.DataFrame(
        {
            "ReferenceTime": (SECONDS + ticks) * TICK_S,
            "CameraFrameNumber": np.arange(len(ticks)),
            "CameraFrameTime": np.arange(len(ticks)) * 8_320_000,
        }
    )


@pytest.mark.parametrize(
    "true, corrupt_value",
    [
        (TRUE, 0xFFFF),  # true micro 0x79FF read as 0xFFFF
        ([30204, 30464, 30724], 0xFF00),  # true micro 0x7700 read as 0xFF00
    ],
)
def test_decodes_corrupted_sample(true, corrupt_value):
    corrupted = list(true)
    corrupted[len(true) // 2] = corrupt_value
    repaired = repair_reference_time(_metadata(corrupted))
    np.testing.assert_allclose(repaired["ReferenceTime"], _metadata(true)["ReferenceTime"], atol=1e-9)


def test_falls_back_to_midpoint():
    metadata = _metadata(TRUE)
    metadata.loc[2, "ReferenceTime"] += 5.0  # not explainable by a 0xFF high byte
    repaired = repair_reference_time(metadata)
    expected = 0.5 * (metadata["ReferenceTime"][1] + metadata["ReferenceTime"][3])
    assert repaired["ReferenceTime"][2] == pytest.approx(expected)


def test_clean_data_with_index_is_unchanged():
    metadata = _metadata(TRUE).set_index("ReferenceTime")
    repaired = repair_reference_time(metadata)
    pd.testing.assert_frame_equal(repaired, metadata)
    assert repaired is not metadata


def test_short_input():
    metadata = _metadata(TRUE[:2])
    pd.testing.assert_frame_equal(repair_reference_time(metadata), metadata)


def test_repair_camera():
    corrupted = list(TRUE)
    corrupted[2] = 0xFFFF
    metadata = _metadata(corrupted).set_index("ReferenceTime")
    camera = MagicMock()
    camera.data = CameraData(metadata=metadata, video_path="video.mp4")
    data = repair_camera(camera)
    np.testing.assert_allclose(data.metadata.index, _metadata(TRUE)["ReferenceTime"], atol=1e-9)
    assert data.video_path == "video.mp4"
    assert camera.data.metadata is metadata
