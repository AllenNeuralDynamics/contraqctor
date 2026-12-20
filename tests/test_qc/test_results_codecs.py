"""Tests for QC artifact codecs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from contraqctor.qc.results import (
    Codec,
    CodecRegistry,
    MatplotlibPngCodec,
    NumpyImagePngCodec,
    PilPngCodec,
    default_registry,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _figure():
    # Figures are saved with bbox_inches="tight" (0.1 in padding per side): 0.8 in + 0.2 in at 10 dpi = 10 px.
    fig = plt.figure(figsize=(0.8, 0.8), dpi=10)
    fig.add_axes((0, 0, 1, 1)).axis("off")
    return fig


def _pil():
    return Image.new("RGB", (10, 10), color=(255, 0, 0))


def _array():
    return np.zeros((10, 10, 3), dtype=np.uint8)


class TestBuiltinCodecs:
    @pytest.mark.parametrize(
        "codec, make_obj",
        [
            (MatplotlibPngCodec(), _figure),
            (PilPngCodec(), _pil),
            (NumpyImagePngCodec(), _array),
        ],
    )
    def test_round_trip(self, tmp_path, codec, make_obj):
        obj = make_obj()
        path = tmp_path / "a.png"
        assert codec.can_encode(obj)
        codec.encode(obj, path)
        assert path.read_bytes().startswith(PNG_SIGNATURE)
        assert list(tmp_path.iterdir()) == [path]
        decoded = codec.decode(path)
        assert isinstance(decoded, Image.Image)
        assert decoded.size == (10, 10)
        plt.close("all")

    @pytest.mark.parametrize(
        "codec, name",
        [(MatplotlibPngCodec, "matplotlib-png"), (PilPngCodec, "pil-png"), (NumpyImagePngCodec, "numpy-png")],
    )
    def test_attributes(self, codec, name):
        assert codec.name == name
        assert codec.media_type == "image/png"
        assert codec.extension == ".png"

    def test_numpy_accepts_image_shapes(self):
        codec = NumpyImagePngCodec()
        assert codec.can_encode(np.zeros((10, 10), dtype=np.uint8))
        assert codec.can_encode(np.zeros((10, 10, 4), dtype=np.uint8))
        assert codec.can_encode(np.zeros((10, 10, 3), dtype=np.float64))
        assert not codec.can_encode(np.zeros((10,), dtype=np.uint8))
        assert not codec.can_encode(np.zeros((10, 10, 2), dtype=np.uint8))
        assert not codec.can_encode("not an array")

    def test_numpy_rejects_int_out_of_range(self):
        arr = np.linspace(0, 1000, 100).astype(np.int64).reshape(10, 10)
        assert not NumpyImagePngCodec().can_encode(arr)
        assert not isinstance(default_registry().find(arr), NumpyImagePngCodec)

    def test_numpy_rejects_float_above_one(self):
        arr = np.zeros((10, 10, 3), dtype=np.float64)
        arr[0, 0, 0] = 2.0
        assert not NumpyImagePngCodec().can_encode(arr)

    def test_numpy_rejects_non_finite_and_empty(self):
        arr = np.zeros((10, 10), dtype=np.float32)
        arr[0, 0] = np.nan
        assert not NumpyImagePngCodec().can_encode(arr)
        assert not NumpyImagePngCodec().can_encode(np.zeros((0, 0), dtype=np.float64))

    def test_numpy_float_round_trip(self, tmp_path):
        arr = np.linspace(0.0, 1.0, 300).reshape(10, 10, 3)
        codec = NumpyImagePngCodec()
        assert codec.can_encode(arr)
        path = tmp_path / "a.png"
        codec.encode(arr, path)
        decoded = codec.decode(path)
        assert decoded.size == (10, 10)
        assert np.array_equal(np.asarray(decoded), (arr * 255).astype(np.uint8))


class _TextCodec(Codec):
    name = "text"
    media_type = "text/plain"
    extension = ".txt"

    def can_encode(self, obj):
        return isinstance(obj, Image.Image)

    def encode(self, obj, path: Path) -> None:
        path.write_text("image")

    def decode(self, path):
        return path.read_text()


class TestCodecRegistry:
    def test_find_picks_right_codec(self):
        registry = default_registry()
        fig = _figure()
        assert isinstance(registry.find(fig), MatplotlibPngCodec)
        assert isinstance(registry.find(_pil()), PilPngCodec)
        assert isinstance(registry.find(_array()), NumpyImagePngCodec)
        assert registry.find("a string") is None
        plt.close(fig)

    def test_registered_codec_wins(self):
        registry = default_registry()
        registry.register(_TextCodec())
        assert isinstance(registry.find(_pil()), _TextCodec)
        assert isinstance(registry.find(_array()), NumpyImagePngCodec)

    def test_register_last(self):
        registry = default_registry()
        registry.register(_TextCodec(), first=False)
        assert isinstance(registry.find(_pil()), PilPngCodec)

    def test_get(self):
        registry = CodecRegistry()
        assert isinstance(registry.get("pil-png"), PilPngCodec)
        with pytest.raises(KeyError):
            registry.get("nope")

    def test_explicit_codecs(self):
        registry = CodecRegistry([_TextCodec()])
        assert registry.find(_array()) is None

    def test_default_registry_is_fresh(self):
        a = default_registry()
        a.register(_TextCodec())
        assert isinstance(default_registry().find(_pil()), PilPngCodec)
