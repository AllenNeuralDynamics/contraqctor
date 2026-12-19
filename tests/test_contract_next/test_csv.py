import pandas as pd

from contraqctor._contract_next.csv import Csv


class TestCsv:
    """Tests for the Csv class."""

    def test_read_csv(self, csv_file):
        """Test reading a CSV file."""
        csv_stream = Csv(csv_file, name="test")

        data = csv_stream.read()
        assert isinstance(data, pd.DataFrame)
        assert list(data.columns) == ["name", "value", "timestamp"]
        assert list(data["name"]) == [f"Test {i}" for i in range(5)]
        assert list(data["value"]) == list(range(5))
        assert list(data["timestamp"]) == [i * 1000 for i in range(5)]

    def test_load_csv(self, csv_file):
        """Test loading a CSV file."""
        csv_stream = Csv(csv_file, name="test")

        csv_stream.load()
        assert csv_stream.has_data
        assert isinstance(csv_stream.data, pd.DataFrame)
        assert list(csv_stream.data.columns) == ["name", "value", "timestamp"]

    def test_with_index(self, csv_file):
        """Test reading a CSV file with a specific index."""
        csv_stream = Csv(csv_file, name="test", index="timestamp")

        data = csv_stream.read()
        assert data.index.name == "timestamp"
        assert data.index.tolist() == [i * 1000 for i in range(5)]
        assert list(data.columns) == ["name", "value"]
        assert "timestamp" not in data.columns

    def test_empty_csv(self, temp_dir):
        """Test reading an empty CSV file (header only)."""
        file_path = temp_dir / "empty.csv"
        df = pd.DataFrame(columns=["name", "value", "timestamp"])
        df.to_csv(file_path, index=False)

        csv_stream = Csv(file_path, name="test")

        data = csv_stream.read()
        assert isinstance(data, pd.DataFrame)
        assert list(data.columns) == ["name", "value", "timestamp"]
        assert len(data) == 0

    def test_no_header(self, temp_dir):
        """Test reading a CSV without strict header."""
        file_path = temp_dir / "no_header.csv"
        with open(file_path, "w") as f:
            f.write("a,b,c\n1,2,3\n4,5,6")

        csv_stream = Csv(file_path, name="test", strict_header=False)

        data = csv_stream.read()
        assert isinstance(data, pd.DataFrame)
        # With strict_header=False, the first row becomes data, not headers
        assert data.iloc[0, 0] == "a"
        assert data.iloc[0, 1] == "b"


def test_settings_are_public_attributes():
    c = Csv("x.csv", delimiter=";", strict_header=False, index="t")
    assert (c.delimiter, c.strict_header, c.index) == (";", False, "t")
    assert c._settings() == {"delimiter": ";", "strict_header": False, "index": "t"}


def test_csv_details_only_when_loaded(tmp_path):
    (tmp_path / "a.csv").write_text("x,y\n1,2\n")
    c = Csv(tmp_path / "a.csv")
    assert c._describe_details() == {}
    c.load()
    assert c._describe_details() == {"columns": ["x", "y"], "n_rows": 1}


def test_delimiter(tmp_path):
    (tmp_path / "a.csv").write_text("x;y\n1;2\n")
    assert list(Csv(tmp_path / "a.csv", delimiter=";").read().columns) == ["x", "y"]


def test_reads_utf8_regardless_of_platform_encoding(tmp_path):
    (tmp_path / "u.csv").write_bytes("\u0394t,x\n\u00b5m,1\n".encode("utf-8"))
    df = Csv(tmp_path / "u.csv").read()
    assert list(df.columns) == ["\u0394t", "x"]
    assert df["\u0394t"][0] == "\u00b5m"
