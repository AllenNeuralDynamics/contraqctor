"""``MapFromPaths``: a collection of streams discovered by globbing a folder."""

import os
from typing import Any, Callable, Sequence, cast

from .base import DataStream, StreamPath
from .collection import DynamicCollection, TStream

__all__ = ["MapFromPaths"]


class MapFromPaths(DynamicCollection[TStream]):
    """One stream per file (or folder) matching ``include`` and not ``exclude``, under ``path``.

    Each match becomes ``factory(match relative to the folder)``, named after the match's stem,
    in stem order. A folder that does not exist is a load error (absence, if the collection is
    optional); a folder with no matches is an empty collection.

    Attributes:
        factory: Builds a stream from a path relative to this collection.
        include: Glob patterns of the matches. Stored as a tuple.
        exclude: Patterns (``PurePath.match``) removed from the matches. Stored as a tuple.

    Examples:
        ```python
        class VrForaging(Dataset):
            behavior_videos = MapFromPaths("behavior-videos", factory=Camera)

        ds = VrForaging("session")
        for camera in ds.behavior_videos:
            camera.data.metadata
        ds.behavior_videos.face_camera
        ```
    """

    factory: Callable[[os.PathLike[str]], TStream]
    include: Sequence[str] = ("*",)
    exclude: Sequence[str] = ()

    def __post_init__(self) -> None:
        """Store ``include`` and ``exclude`` as tuples (a single string is one pattern)."""
        self.include = (self.include,) if isinstance(self.include, str) else tuple(self.include)
        self.exclude = (self.exclude,) if isinstance(self.exclude, str) else tuple(self.exclude)

    def _read(self) -> list[TStream]:
        """Glob the folder and build one stream per match.

        Returns:
            The streams, sorted by stem.

        Raises:
            FileNotFoundError: If the folder does not exist.
            ValueError: If two matches have the same stem.
        """
        base = self.resolved_path
        if not base.exists():
            raise FileNotFoundError(f"Folder of stream '{self.resolved_name}' does not exist: {base}")
        hits: dict[StreamPath, None] = {}
        for pattern in self.include:
            for hit in base.glob(pattern):
                if not any(hit.match(excluded) for excluded in self.exclude):
                    hits[hit] = None
        by_stem: dict[str, StreamPath] = {}
        for hit in hits:
            if hit.stem in by_stem:
                raise ValueError(
                    f"Stream '{self.resolved_name}': '{by_stem[hit.stem]}' and '{hit}' have the same stem '{hit.stem}'."
                )
            by_stem[hit.stem] = hit
        children: list[TStream] = []
        for stem in sorted(by_stem):
            child = self.factory(by_stem[stem].relative_to(base))
            object.__setattr__(cast(DataStream[Any], child), "_default_name", stem)
            children.append(child)
        return children
