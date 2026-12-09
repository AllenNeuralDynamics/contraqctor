from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from contraqctor.contract.camera import CameraData
from contraqctor.repair.camera import repair_camera, repair_camera_metadata
from contraqctor.repair.harp import HARP_TICK_S, HARP_TICKS_PER_SECOND

TRUE_TICKS = np.array([30711, 30971, 31231, 31491, 31751])
CORRUPT_TICKS = TRUE_TICKS.copy()
CORRUPT_TICKS[2] = 0xFFFF


def _metadata(ticks: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ReferenceTime": (787718 * HARP_TICKS_PER_SECOND + ticks) * HARP_TICK_S,
            "CameraFrameNumber": np.arange(len(ticks)),
            "CameraFrameTime": np.arange(len(ticks)) * 8_320_000,
        }
    )


@pytest.fixture
def corrupted():
    return _metadata(CORRUPT_TICKS)


@pytest.fixture
def expected():
    return _metadata(TRUE_TICKS)


class TestRepairCameraMetadata:
    def test_reference_time_as_column(self, corrupted, expected):
        repaired, repairs = repair_camera_metadata(corrupted)
        assert [r.index for r in repairs] == [2]
        np.testing.assert_allclose(repaired["ReferenceTime"], expected["ReferenceTime"], atol=1e-9)
        pd.testing.assert_frame_equal(repaired.drop(columns="ReferenceTime"), corrupted.drop(columns="ReferenceTime"))

    def test_reference_time_as_index(self, corrupted, expected):
        repaired, repairs = repair_camera_metadata(corrupted.set_index("ReferenceTime"))
        assert repaired.index.name == "ReferenceTime"
        assert len(repairs) == 1
        np.testing.assert_allclose(repaired.index, expected["ReferenceTime"], atol=1e-9)

    def test_does_not_modify_input(self, corrupted):
        original = corrupted.copy()
        repair_camera_metadata(corrupted)
        pd.testing.assert_frame_equal(corrupted, original)

    def test_missing_reference_time(self, corrupted):
        with pytest.raises(KeyError):
            repair_camera_metadata(corrupted.drop(columns="ReferenceTime"))


class TestRepairCamera:
    def test_returns_new_camera_data(self, corrupted, expected):
        data = CameraData(metadata=corrupted.set_index("ReferenceTime"), video_path="video.mp4")
        camera = MagicMock()
        camera.data = data
        new_data, repairs = repair_camera(camera)
        assert new_data is not data
        assert new_data.video_path == data.video_path
        assert len(repairs) == 1
        np.testing.assert_allclose(new_data.metadata.index, expected["ReferenceTime"], atol=1e-9)
