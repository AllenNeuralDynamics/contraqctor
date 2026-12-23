"""Camera stream: frame metadata plus a reference to the video file."""

import pathlib
import typing as t
from contextlib import contextmanager
from dataclasses import dataclass

import pandas as pd
from cv2 import CAP_PROP_FRAME_COUNT, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_WIDTH, VideoCapture

from .base import FolderListings, Reader, StreamPath, _list_folder, local_file, resolve_path


@dataclass(frozen=True)
class CameraData:
    """Container for camera data including metadata and video file reference.

    Attributes:
        metadata: DataFrame containing camera frame metadata such as timestamps and frame indices.
        video_path: Path object of the video file associated with the metadata.
    """

    metadata: pd.DataFrame
    video_path: StreamPath

    @property
    def has_video(self) -> bool:
        """Check if the referenced video file exists and can be opened.

        Returns:
            bool: True if the video file exists and can be opened, False otherwise.
        """
        if self.video_path is None or not self.video_path.exists():
            return False
        try:
            with self.as_video_capture() as video:
                return video.isOpened()
        except Exception:
            return False

    @contextmanager
    def as_video_capture(self) -> t.Iterator[VideoCapture]:
        """Context manager for handling video capture resources.

        The video is obtained as a local file through `local_file` and the capture is
        released after use, even if an exception occurs.

        Yields:
            VideoCapture: OpenCV VideoCapture object for the video file.

        Examples:
            ```python
            with camera_data.as_video_capture() as cap:
                ret, frame = cap.read()
            ```
        """
        with local_file(self.video_path) as local:
            cap = VideoCapture(str(local))
            try:
                yield cap
            finally:
                cap.release()

    @property
    def video_frame_count(self) -> int:
        """Get the total number of frames in the video.

        Returns:
            int: The number of frames in the video file.
        """
        with self.as_video_capture() as video:
            return int(video.get(CAP_PROP_FRAME_COUNT))

    @property
    def video_frame_size(self) -> t.Tuple[int, int]:
        """Get the dimensions of the video frames.

        Returns:
            tuple: The width and height of video frames in pixels.
        """
        with self.as_video_capture() as video:
            return int(video.get(CAP_PROP_FRAME_WIDTH)), int(video.get(CAP_PROP_FRAME_HEIGHT))


class Camera(Reader[CameraData]):
    """Camera data stream: reads frame metadata CSV and locates the video file.

    Attributes:
        metadata_name: Base filename of the CSV file containing frame metadata.
        video_name: Base filename of the video file (without extension).

    Examples:
        ```python
        cam = Camera("recordings/camera1", metadata_name="metadata", video_name="video")
        print(cam.data.metadata)
        ```
    """

    metadata_name: str = "metadata"
    video_name: str = "video"

    def _read(self) -> CameraData:
        """Read the metadata CSV and locate the video file, without opening the video.

        Returns:
            CameraData: Metadata DataFrame indexed by ReferenceTime and the video path object.

        Raises:
            ValueError: If metadata is missing required columns.
            FileNotFoundError: If no video file matching the specified name is found.
        """
        root = self.resolved_path
        metadata_path = resolve_path(root, pathlib.PurePath(self.metadata_name + ".csv"))
        with metadata_path.open("r", encoding="utf-8", newline="") as f:
            metadata = pd.read_csv(f, header=0)
        required_columns = {"ReferenceTime", "CameraFrameNumber", "CameraFrameTime"}
        if not required_columns.issubset(metadata.columns):
            raise ValueError(f"Metadata is missing required columns: {required_columns - set(metadata.columns)}")
        metadata.set_index("ReferenceTime", inplace=True)

        candidates = self._video_candidates(root)
        if len(candidates) == 0:
            raise FileNotFoundError(f"No video file found with name '{self.video_name}' and any extension in {root}")
        return CameraData(metadata=metadata, video_path=candidates[0])

    def _video_candidates(self, root: StreamPath) -> list[StreamPath]:
        """Find the video files named ``video_name`` with any extension.

        An exact match of the name is preferred. Otherwise the folder is listed and each entry
        whose stem differs from ``video_name`` only in case is resolved through ``resolve_path``
        (which warns about the case drift).

        Args:
            root: The camera folder.

        Returns:
            The video files, sorted by name.
        """
        exact = sorted(root.glob(f"{self.video_name}.*"), key=lambda path: path.name)
        if exact:
            return exact
        folded = self.video_name.casefold()
        listings: FolderListings = {}
        names = listings[str(root)] = _list_folder(root)
        suffixes = sorted({pathlib.PurePath(n).suffix for n in names if pathlib.PurePath(n).stem.casefold() == folded})
        return [
            resolve_path(root, pathlib.PurePath(self.video_name + suffix), listings=listings) for suffix in suffixes
        ]

    def _describe_details(self) -> dict[str, t.Any]:
        """Frame count and frame rate from the metadata; never opens the video.

        Returns:
            dict: ``n_frames`` and ``fps`` when data is loaded, otherwise empty.
        """
        if not self.has_data:
            return {}
        index = self.data.metadata.index
        n = len(index)
        span = float(index[-1] - index[0]) if n >= 2 else 0.0
        fps = (n - 1) / span if n >= 2 and span != 0 else None
        return {"n_frames": n, "fps": fps}
