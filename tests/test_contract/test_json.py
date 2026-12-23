import json

import pandas as pd
import pydantic
from conftest import MockModel

from contraqctor.contract.collection import Collection
from contraqctor.contract.json import (
    Json,
    ManyPydanticModel,
    MultiLineJson,
    PydanticModel,
    SoftwareEvents,
)


class TestJson:
    """Tests for the Json class."""

    def test_read_json(self, json_file):
        """Test reading a JSON file."""
        json_stream = Json(json_file, name="test")

        data = json_stream.read()
        assert isinstance(data, dict)
        assert data["name"] == "Test 0"
        assert data["value"] == 0
        assert data["timestamp"] == 0

    def test_load_json(self, json_file):
        """Test loading a JSON file."""
        json_stream = Json(json_file, name="test")

        json_stream.load()
        assert json_stream.has_data
        assert isinstance(json_stream.data, dict)
        assert json_stream.data["name"] == "Test 0"
        assert json_stream.data["value"] == 0
        assert json_stream.data["timestamp"] == 0


class TestMultiLineJson:
    """Tests for the MultiLineJson class."""

    def test_read_jsonl(self, jsonl_file):
        """Test reading a JSONL file."""
        jsonl_stream = MultiLineJson(jsonl_file, name="test")

        data = jsonl_stream.read()
        assert isinstance(data, list)
        assert len(data) == 5
        assert [d["name"] for d in data] == [f"Test {i}" for i in range(5)]
        assert [d["value"] for d in data] == list(range(5))
        assert [d["timestamp"] for d in data] == [i * 1000 for i in range(5)]

    def test_load_jsonl(self, jsonl_file):
        """Test loading a JSONL file."""
        jsonl_stream = MultiLineJson(jsonl_file, name="test")

        jsonl_stream.load()
        assert jsonl_stream.has_data
        assert len(jsonl_stream.data) == 5
        assert [d["name"] for d in jsonl_stream.data] == [f"Test {i}" for i in range(5)]
        assert [d["value"] for d in jsonl_stream.data] == list(range(5))
        assert [d["timestamp"] for d in jsonl_stream.data] == [i * 1000 for i in range(5)]


class TestPydanticModel:
    """Tests for the PydanticModel class."""

    def test_read_pydantic(self, temp_dir):
        """Test reading a JSON file into a Pydantic model."""
        file_path = temp_dir / "model.json"
        data_raw = MockModel(name="Test", value=42, timestamp=0)

        with open(file_path, "w") as f:
            json.dump(data_raw.model_dump(), f)

        model_stream = PydanticModel(file_path, name="test", model=MockModel)

        data = model_stream.read()
        assert isinstance(data, MockModel)
        assert data == data_raw

    def test_load_pydantic(self, temp_dir):
        """Test loading a JSON file into a Pydantic model."""
        # Create a file with model data
        file_path = temp_dir / "model.json"
        data_raw = MockModel(name="Test", value=42, timestamp=0)

        with open(file_path, "w") as f:
            json.dump(data_raw.model_dump(), f)

        model_stream = PydanticModel(file_path, name="test", model=MockModel)

        model_stream.load()
        assert model_stream.has_data
        assert isinstance(model_stream.data, MockModel)
        assert model_stream.data == data_raw


class TestManyPydanticModel:
    """Tests for the ManyPydanticModel class."""

    def test_read_many_pydantic(self, temp_dir):
        """Test reading a JSONL file into a DataFrame of Pydantic models."""
        file_path = temp_dir / "models.jsonl"
        data = [MockModel(name=f"Test {i}", value=i, timestamp=i * 1000) for i in range(2)]

        with open(file_path, "w") as f:
            for item in data:
                f.write(json.dumps(item.model_dump()) + "\n")

        models_stream = ManyPydanticModel(file_path, name="test", model=MockModel)

        df = models_stream.read()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert data == [MockModel(**row) for row in df.to_dict(orient="records")]

    def test_with_column_renaming(self, temp_dir):
        """Test reading models with column renaming."""
        file_path = temp_dir / "models.jsonl"
        data = [MockModel(name=f"Test {i}", value=i, timestamp=i * 1000) for i in range(2)]

        with open(file_path, "w") as f:
            for item in data:
                f.write(json.dumps(item.model_dump()) + "\n")

        models_stream = ManyPydanticModel(
            file_path, name="test", model=MockModel, column_names={"name": "subject_name", "value": "score"}
        )

        df = models_stream.read()
        assert "subject_name" in df.columns
        assert "score" in df.columns
        assert list(df["subject_name"]) == ["Test 0", "Test 1"]
        assert list(df["score"]) == [0, 1]
        assert list(df["timestamp"]) == [0, 1000]
        assert "name" not in df.columns
        assert "value" not in df.columns
        assert "timestamp" in df.columns

    def test_with_index(self, temp_dir):
        """Test reading models with a specific index."""
        file_path = temp_dir / "models.jsonl"
        data = [MockModel(name=f"Test {i}", value=i, timestamp=i * 1000) for i in range(2)]

        with open(file_path, "w") as f:
            for item in data:
                f.write(json.dumps(item.model_dump()) + "\n")

        models_stream = ManyPydanticModel(file_path, name="test", model=MockModel, index="timestamp")

        df = models_stream.read()
        assert df.index.name == "timestamp"
        assert df.index.tolist() == [0, 1000]


def test_settings_are_public_attributes():
    assert SoftwareEvents("e.json").index == "timestamp"
    assert Json("x.json", encoding="latin-1").encoding == "latin-1"


def test_pydantic_model_data_type_and_settings():
    class M(pydantic.BaseModel):
        k: int

    p = PydanticModel("m.json", model=M)
    assert p._data_type() is M and p._settings()["model"] is M


def test_reads_relative_to_parent(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "r.json").write_text('{"k": 1}')

    class C(Collection):
        r = Json("d/r.json")

    assert C(tmp_path).r.data == {"k": 1}


def test_pydantic_model_data_is_model_instance(tmp_path):
    class M(pydantic.BaseModel):
        k: int

    (tmp_path / "m.json").write_text('{"k": 2}')
    assert PydanticModel(tmp_path / "m.json", model=M).data == M(k=2)


def test_software_events_defaults(tmp_path):
    (tmp_path / "e.json").write_text(
        '{"timestamp": 1.0, "timestamp_source": "harp", "name": "n", "data": null, "data_type": "null"}\n'
    )
    df = SoftwareEvents(tmp_path / "e.json").read()
    assert df.index.name == "timestamp"


def test_describe_details_empty(tmp_path):
    assert Json("x.json")._describe_details() == {}
    assert ManyPydanticModel("x.json", model=pydantic.BaseModel)._describe_details() == {}


class _Reward(pydantic.BaseModel):
    amount: float


def _write_events(path):
    lines = [json.dumps({"name": "reward", "timestamp": float(i), "data": {"amount": i}}) for i in range(2)]
    path.write_text("\n".join(lines) + "\n")


def test_many_pydantic_as_models(tmp_path):
    (tmp_path / "m.jsonl").write_text('{"k": 1, "t": 10}\n{"k": 2, "t": 20}\n')

    class M(pydantic.BaseModel):
        k: int
        t: int

    df = ManyPydanticModel(tmp_path / "m.jsonl", model=M, index="t", as_models=True).data
    assert list(df.columns) == ["model"]
    assert df.index.name == "t"
    assert list(df.index) == [10, 20]
    assert list(df["model"]) == [M(k=1, t=10), M(k=2, t=20)]

    df = ManyPydanticModel(tmp_path / "m.jsonl", model=M, as_models=True, model_column="obj").data
    assert list(df.columns) == ["obj"]
    assert list(df.index) == [0, 1]


def test_software_events_generic_parses_typed_data(tmp_path):
    _write_events(tmp_path / "e.json")
    stream = SoftwareEvents[_Reward](tmp_path / "e.json", as_models=True)
    df = stream.data
    assert df.index.name == "timestamp"
    assert [e.data for e in df["model"]] == [_Reward(amount=0), _Reward(amount=1)]
    assert stream._clone().model is stream.model


def test_software_events_default_unchanged(tmp_path):
    _write_events(tmp_path / "e.json")
    df = SoftwareEvents(tmp_path / "e.json").data
    assert "data" in df.columns
    assert df["data"].iloc[1] == {"amount": 1}
