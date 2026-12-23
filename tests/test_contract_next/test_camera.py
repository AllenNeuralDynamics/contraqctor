import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from contraqctor._contract_next.camera import (
    CAP_PROP_FRAME_COUNT,
    CAP_PROP_FRAME_HEIGHT,
    CAP_PROP_FRAME_WIDTH,
    Camera,
    CameraData,
)

MOD = "contraqctor._contract_next.camera"


@pytest.fixture
def camera_dir(temp_dir):
    pd.DataFrame(
        {
            "ReferenceTime": [0.0, 0.1, 0.2, 0.3],
            "CameraFrameNumber": [0, 1, 2, 3],
            "CameraFrameTime": [1000.0, 1033.3, 1066.7, 1100.0],
        }
    ).to_csv(temp_dir / "metadata.csv", index=False)
    with open(temp_dir / "video.avi", "wb") as f:
        f.write(b"RIFF\x24\x00\x00\x00AVI \x10\x00\x00\x00LIST\x14\x00\x00\x00hdrlavih\x08\x00\x00\x00\x2a\x00\x00\x00")
    return temp_dir


class TestCamera:
    def test_read_camera(self, camera_dir):
        data = Camera(camera_dir, metadata_name="metadata", video_name="video").read()
        assert isinstance(data, CameraData)
        assert len(data.metadata) == 4
        assert list(data.metadata.index) == [0.0, 0.1, 0.2, 0.3]
        assert list(data.metadata["CameraFrameNumber"]) == [0, 1, 2, 3]
        assert os.path.samefile(data.video_path, camera_dir / "video.avi")

    def test_load_camera(self, camera_dir):
        stream = Camera(camera_dir).load()
        assert stream.has_data
        assert isinstance(stream.data, CameraData)
        assert len(stream.data.metadata) == 4

    def test_missing_metadata_columns(self, temp_dir):
        pd.DataFrame({"ReferenceTime": [0.0, 0.1], "CameraFrameTime": [1000.0, 1033.3]}).to_csv(
            temp_dir / "metadata.csv", index=False
        )
        (temp_dir / "video.avi").write_bytes(b"dummy")
        with pytest.raises(ValueError, match="missing required columns"):
            Camera(temp_dir).read()

    def test_missing_video(self, temp_dir):
        pd.DataFrame(
            {"ReferenceTime": [0.0, 0.1], "CameraFrameNumber": [0, 1], "CameraFrameTime": [1000.0, 1033.3]}
        ).to_csv(temp_dir / "metadata.csv", index=False)
        with pytest.raises(FileNotFoundError, match="No video file found"):
            Camera(temp_dir).read()

    def test_custom_names(self, temp_dir):
        pd.DataFrame({"ReferenceTime": [0.0], "CameraFrameNumber": [0], "CameraFrameTime": [1.0]}).to_csv(
            temp_dir / "m.csv", index=False
        )
        (temp_dir / "v.mp4").write_bytes(b"x")
        data = Camera(temp_dir, metadata_name="m", video_name="v").data
        assert data.video_path.name == "v.mp4"

    def test_settings_and_details(self, camera_dir):
        cam = Camera(camera_dir, video_name="video")
        assert cam._settings() == {"metadata_name": "metadata", "video_name": "video"}
        assert cam._describe_details() == {}
        cam.load()
        details = cam._describe_details()
        assert details["n_frames"] == 4
        assert details["fps"] == pytest.approx(3 / 0.3)

    def test_fps_none_for_single_frame_or_zero_span(self, temp_dir):
        pd.DataFrame({"ReferenceTime": [0.0], "CameraFrameNumber": [0], "CameraFrameTime": [1.0]}).to_csv(
            temp_dir / "metadata.csv", index=False
        )
        (temp_dir / "video.avi").write_bytes(b"x")
        cam = Camera(temp_dir).load()
        assert cam._describe_details() == {"n_frames": 1, "fps": None}
        pd.DataFrame({"ReferenceTime": [1.0, 1.0], "CameraFrameNumber": [0, 1], "CameraFrameTime": [1.0, 2.0]}).to_csv(
            temp_dir / "metadata.csv", index=False
        )
        cam = Camera(temp_dir).load()
        assert cam._describe_details() == {"n_frames": 2, "fps": None}

    def test_metadata_read_does_not_open_video(self, camera_dir, monkeypatch):
        monkeypatch.setattr(f"{MOD}.local_file", lambda p: (_ for _ in ()).throw(AssertionError("opened video")))
        assert not Camera(camera_dir).load().has_error

    def test_video_capture_goes_through_local_file(self, camera_dir, monkeypatch):
        seen = []

        @contextmanager
        def spy(p):
            seen.append(p)
            yield Path(p)

        monkeypatch.setattr(f"{MOD}.local_file", spy)
        data = Camera(camera_dir).data
        with data.as_video_capture():
            pass
        assert seen == [data.video_path]


class TestCameraData:
    @pytest.fixture
    def data(self, camera_dir):
        md = pd.DataFrame(
            {"ReferenceTime": [0.0, 0.1], "CameraFrameNumber": [0, 1], "CameraFrameTime": [1.0, 2.0]}
        ).set_index("ReferenceTime")
        return CameraData(metadata=md, video_path=camera_dir / "video.avi")

    def test_video_frame_count(self, data):
        with patch(f"{MOD}.VideoCapture") as mock_video:
            mock_video.return_value.get.side_effect = lambda prop: 30 if prop == CAP_PROP_FRAME_COUNT else 0
            assert data.video_frame_count == 30

    def test_video_frame_size(self, data):
        with patch(f"{MOD}.VideoCapture") as mock_video:
            mock_video.return_value.get.side_effect = lambda prop: {
                CAP_PROP_FRAME_WIDTH: 640,
                CAP_PROP_FRAME_HEIGHT: 480,
            }.get(prop, 0)
            assert data.video_frame_size == (640, 480)

    def test_has_video_false_when_missing(self, data, temp_dir):
        missing = CameraData(metadata=data.metadata, video_path=temp_dir / "nope.avi")
        assert not missing.has_video

    def test_has_video_true_and_exception(self, data):
        with patch(f"{MOD}.VideoCapture") as mock_video:
            mock_video.return_value.isOpened.return_value = True
            assert data.has_video
            mock_video.side_effect = RuntimeError
            assert not data.has_video
