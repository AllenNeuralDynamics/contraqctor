"""Codecs that write QC artifacts (figures, images) to files with a media type for display."""

import abc
import io
import typing as t
from pathlib import Path

from contraqctor.qc.serializers import (
    figure_to_png_bytes,
    is_matplotlib_figure,
    is_numpy_image,
    is_pil_image,
    numpy_to_png_bytes,
    pil_to_png_bytes,
)

__all__ = [
    "Codec",
    "CodecRegistry",
    "MatplotlibPngCodec",
    "NumpyImagePngCodec",
    "PilPngCodec",
    "default_registry",
]


class Codec(abc.ABC):
    """Encodes one kind of object to a file, and decodes it back.

    Paths may be ``pathlib.Path`` or any path object with the same API (for example an
    fsspec-backed ``UPath``); codecs only use ``write_bytes``/``read_bytes`` and friends.

    Attributes:
        name: Unique codec name, recorded alongside the artifact.
        media_type: IANA media type of the encoded file (e.g. ``image/png``).
        extension: File extension including the leading dot (e.g. ``.png``).
    """

    name: t.ClassVar[str]
    media_type: t.ClassVar[str]
    extension: t.ClassVar[str]

    @abc.abstractmethod
    def can_encode(self, obj: t.Any) -> bool:
        """Return whether this codec can encode ``obj``.

        Args:
            obj: Object to check.

        Returns:
            bool: True if ``encode`` accepts ``obj``.
        """

    @abc.abstractmethod
    def encode(self, obj: t.Any, path: Path) -> None:
        """Write ``obj`` to exactly ``path``.

        Args:
            obj: Object to encode.
            path: Destination file; its parent directory must exist.
        """

    @abc.abstractmethod
    def decode(self, path: Path) -> t.Any:
        """Read an object back from ``path``.

        Args:
            path: File previously written by ``encode``.

        Returns:
            The decoded object.
        """


class _PngCodec(Codec):
    """Shared PNG behavior: media type, extension and decoding to a PIL image."""

    media_type = "image/png"
    extension = ".png"

    def decode(self, path: Path) -> t.Any:
        """Read the PNG at ``path`` into a fully loaded ``PIL.Image.Image``.

        Args:
            path: PNG file to read.

        Returns:
            PIL.Image.Image: The decoded image.
        """
        from PIL import Image

        image = Image.open(io.BytesIO(path.read_bytes()))
        image.load()
        return image


class MatplotlibPngCodec(_PngCodec):
    """Encodes a matplotlib ``Figure`` as PNG."""

    name = "matplotlib-png"

    def can_encode(self, obj: t.Any) -> bool:
        """Return whether ``obj`` is a matplotlib Figure."""
        return is_matplotlib_figure(obj)

    def encode(self, obj: t.Any, path: Path) -> None:
        """Render the figure to PNG at ``path``."""
        path.write_bytes(figure_to_png_bytes(obj))


class PilPngCodec(_PngCodec):
    """Encodes a ``PIL.Image.Image`` as PNG."""

    name = "pil-png"

    def can_encode(self, obj: t.Any) -> bool:
        """Return whether ``obj`` is a PIL Image."""
        return is_pil_image(obj)

    def encode(self, obj: t.Any, path: Path) -> None:
        """Save the image as PNG at ``path``."""
        path.write_bytes(pil_to_png_bytes(obj))


class NumpyImagePngCodec(_PngCodec):
    """Encodes an image-shaped numpy array (HxW, HxWx3 or HxWx4) as PNG.

    Only arrays that are valid images are accepted: non-empty, with dtype ``uint8``, or a
    floating dtype with every value finite and inside [0, 1] (scaled by 255). Anything else
    is rejected so it is not silently corrupted by a cast to ``uint8``.
    """

    name = "numpy-png"

    def can_encode(self, obj: t.Any) -> bool:
        """Return whether ``obj`` is an image-shaped ``uint8`` array or float array in [0, 1]."""
        if not is_numpy_image(obj) or obj.size == 0:
            return False
        import numpy as np

        if obj.dtype == np.uint8:
            return True
        if np.issubdtype(obj.dtype, np.floating):
            return bool(np.all(np.isfinite(obj)) and obj.min() >= 0.0 and obj.max() <= 1.0)
        return False

    def encode(self, obj: t.Any, path: Path) -> None:
        """Convert the array to an image and save it as PNG at ``path``."""
        path.write_bytes(numpy_to_png_bytes(obj))


class CodecRegistry:
    """An ordered collection of codecs; ``find`` returns the first that accepts an object."""

    def __init__(self, codecs: t.Optional[t.Iterable[Codec]] = None) -> None:
        """Create a registry.

        Args:
            codecs: Codecs in lookup order. Defaults to the built-in PNG codecs.
        """
        if codecs is None:
            codecs = [MatplotlibPngCodec(), PilPngCodec(), NumpyImagePngCodec()]
        self._codecs: t.List[Codec] = list(codecs)

    @property
    def codecs(self) -> t.Tuple[Codec, ...]:
        """The registered codecs in lookup order."""
        return tuple(self._codecs)

    def register(self, codec: Codec, *, first: bool = True) -> None:
        """Add a codec.

        Args:
            codec: Codec to add.
            first: If True (the default), the codec is checked before all others;
                otherwise after them.
        """
        if first:
            self._codecs.insert(0, codec)
        else:
            self._codecs.append(codec)

    def find(self, obj: t.Any) -> t.Optional[Codec]:
        """Return the first codec, in registry order, that can encode ``obj``.

        Args:
            obj: Object to encode.

        Returns:
            The matching codec, or None if no codec accepts ``obj``.
        """
        for codec in self._codecs:
            if codec.can_encode(obj):
                return codec
        return None

    def get(self, name: str) -> Codec:
        """Return the first registered codec named ``name``.

        Args:
            name: Codec name.

        Returns:
            The codec.

        Raises:
            KeyError: If no codec has that name.
        """
        for codec in self._codecs:
            if codec.name == name:
                return codec
        raise KeyError(name)


def default_registry() -> CodecRegistry:
    """Return a new registry holding the built-in codecs.

    Returns:
        CodecRegistry: A fresh registry; changes to it do not affect other registries.
    """
    return CodecRegistry()
