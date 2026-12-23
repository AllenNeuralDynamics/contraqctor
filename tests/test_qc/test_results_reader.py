"""Tests for reading QC results from a results folder (flat or the older nested layout)."""

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from contraqctor.qc._context_extensions import ContextExportableObj
from contraqctor.qc.base import Runner, Suite
from contraqctor.qc.results import (
    RESULTS_FILE,
    RESULTS_FOLDER,
    Artifact,
    ResultsFile,
    artifact_bytes,
    default_registry,
    load_artifact,
    read_results,
    write_results,
)

EXAMPLE = Path(__file__).parent / "fixtures" / "contraqctor_qc_example"


class ImageSuite(Suite):
    def test_image(self):
        image = Image.new("RGB", (8, 6), "red")
        return self.pass_test({"mean": 0.5}, "ok", context={"asset": ContextExportableObj(image)})


@pytest.fixture
def written(tmp_path) -> Path:
    """A results folder in the older nested layout, ``<session>/contraqctor_qc``."""
    results = Runner().add_suite(ImageSuite(), "Group A").run_all()
    return write_results(results, tmp_path / "session" / RESULTS_FOLDER)


@pytest.fixture
def flat(tmp_path) -> Path:
    """A results folder in the runner layout, ``<output>/<asset>``."""
    results = Runner().add_suite(ImageSuite(), "Group A").run_all()
    return write_results(results, tmp_path / "output" / "my_asset")


def _on_disk(folder: Path) -> ResultsFile:
    return ResultsFile.model_validate_json((folder / RESULTS_FILE).read_text(encoding="utf-8"))


def test_read_results_folder_equals_written(written):
    assert read_results(written) == _on_disk(written)


def test_read_results_via_parent(written):
    assert read_results(written.parent) == _on_disk(written)


def test_read_results_accepts_str(written):
    assert read_results(str(written.parent)) == _on_disk(written)


def test_read_flat_results_folder(flat):
    results = read_results(flat)
    assert results == _on_disk(flat)
    (artifact,) = results.results[0].artifacts
    assert load_artifact(flat, artifact).size == (8, 6)
    assert artifact_bytes(str(flat), artifact) == (flat / artifact.path).read_bytes()


def test_flat_folder_parent_is_not_a_results_folder(flat):
    with pytest.raises(FileNotFoundError):
        read_results(flat.parent)


def test_read_old_nested_layout_from_asset(tmp_path):
    asset = tmp_path / "asset"
    shutil.copytree(EXAMPLE, asset / RESULTS_FOLDER)
    results = read_results(asset)
    assert results == _on_disk(asset / RESULTS_FOLDER)
    artifact = next(a for entry in results.results for a in entry.artifacts)
    assert artifact_bytes(asset, artifact) == (asset / RESULTS_FOLDER / artifact.path).read_bytes()
    assert load_artifact(asset, artifact) is not None


def test_read_results_committed_example():
    results = read_results(EXAMPLE)
    assert results.format_version == 1
    assert any(entry.artifacts for entry in results.results)


def test_load_artifact_returns_pil_image_of_right_size(written):
    results = read_results(written)
    (artifact,) = results.results[0].artifacts
    image = load_artifact(written, artifact)
    assert isinstance(image, Image.Image)
    assert image.size == (8, 6)


def test_load_artifact_via_parent_with_registry(written):
    results = read_results(written.parent)
    (artifact,) = results.results[0].artifacts
    image = load_artifact(written.parent, artifact, default_registry())
    assert image.size == (8, 6)


def test_load_artifact_unknown_codec_raises_key_error(written):
    artifact = Artifact(name="x", codec="nope", media_type="image/png", path="assets/x.png")
    with pytest.raises(KeyError):
        load_artifact(written, artifact)


def test_artifact_bytes(written):
    (artifact,) = read_results(written).results[0].artifacts
    data = artifact_bytes(written.parent, artifact)
    assert data == (written / artifact.path).read_bytes()
    assert data.startswith(b"\x89PNG")


def test_unknown_format_version_raises_value_error(tmp_path):
    folder = tmp_path / RESULTS_FOLDER
    shutil.copytree(EXAMPLE, folder)
    raw = json.loads((folder / RESULTS_FILE).read_text(encoding="utf-8"))
    raw["format_version"] = 2
    raw["results"] = "not even a list"
    (folder / RESULTS_FILE).write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="2") as excinfo:
        read_results(folder)
    assert "format_version" in str(excinfo.value) or "format version" in str(excinfo.value)
    assert type(excinfo.value) is ValueError


def test_missing_folder_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_results(tmp_path / "does-not-exist")


def test_parent_without_results_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_results(tmp_path)


@pytest.mark.parametrize(
    "path",
    ["../secret.png", "assets/../../secret.png", "/etc/passwd", "C:/Windows/win.ini", "\\\\server\\share\\x.png"],
)
def test_escaping_artifact_path_raises_value_error(written, path):
    artifact = Artifact(name="x", codec="pil-png", media_type="image/png", path=path)
    with pytest.raises(ValueError):
        artifact_bytes(written, artifact)
    with pytest.raises(ValueError):
        load_artifact(written, artifact)
