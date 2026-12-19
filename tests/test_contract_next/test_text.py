import pytest

from contraqctor._contract_next.collection import Collection
from contraqctor._contract_next.text import Text


class TestText:
    """Tests for the Text class."""

    def test_read_text(self, text_file):
        """Test reading a text file."""
        text_stream = Text(text_file, name="test")

        data = text_stream.read()
        assert data == "Test content"

    def test_load_text(self, text_file):
        """Test loading a text file."""
        text_stream = Text(text_file, name="test")

        text_stream.load()
        assert text_stream.has_data
        assert text_stream.data == "Test content"

    def test_custom_encoding(self, temp_dir):
        """Test reading a text file with custom encoding."""
        file_path = temp_dir / "utf16.txt"
        text = "Hello, 世界!"

        with open(file_path, "w", encoding="utf-16") as f:
            f.write(text)

        text_stream = Text(file_path, name="test", encoding="utf-16")

        data = text_stream.read()
        assert data == text

    def test_nonexistent_file(self, temp_dir):
        """Test reading a nonexistent file."""
        nonexistent_path = temp_dir / "nonexistent.txt"

        text_stream = Text(nonexistent_path, name="test")

        with pytest.raises(FileNotFoundError):
            text_stream.read()

    def test_empty_file(self, temp_dir):
        """Test reading an empty file."""
        file_path = temp_dir / "empty.txt"
        with open(file_path, "w") as _:
            pass

        text_stream = Text(file_path, name="test")

        data = text_stream.read()
        assert data == ""


def test_settings_are_public_attributes():
    assert Text("x.txt", encoding="latin-1").encoding == "latin-1"
    assert Text("x.txt")._settings() == {"encoding": "UTF-8"}


def test_missing_file_is_load_error(tmp_path):
    s = Text(tmp_path / "nope.txt").load()
    assert s.has_error and isinstance(s.collect_errors()[0].exception, FileNotFoundError)


def test_reads_relative_to_parent(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "r.txt").write_text("hi")

    class C(Collection):
        r = Text("d/r.txt")

    assert C(tmp_path).r.data == "hi"


def test_reader_does_not_use_builtin_open(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text("hi")
    path = tmp_path / "a.txt"

    def boom(*a, **k):
        raise AssertionError("builtin open")

    monkeypatch.setattr("builtins.open", boom)
    assert Text(path).read() == "hi"
