"""JSON streams: single objects, JSON lines, and pydantic-validated models."""

import json
from typing import Any, Generic

import aind_behavior_services.data_types
import pandas as pd
import pydantic
from typing_extensions import TypeVar

from .base import Reader

__all__ = ["Json", "MultiLineJson", "PydanticModel", "ManyPydanticModel", "SoftwareEvents"]

TModel = TypeVar("TModel", bound=pydantic.BaseModel)


class Json(Reader[dict[str, Any]]):
    """A JSON file holding a single object.

    Attributes:
        encoding: Character encoding of the file.

    Examples:
        ```python
        config = Json("config/settings.json")
        api_key = config.data.get("api_key")
        ```
    """

    encoding: str = "UTF-8"

    def _read(self) -> dict[str, Any]:
        """Parse the file as one JSON object.

        Returns:
            The parsed object.
        """
        with self.resolved_path.open("r", encoding=self.encoding) as file:
            return json.load(file)


class MultiLineJson(Reader[list[dict[str, Any]]]):
    """A JSON-lines file: one JSON object per line.

    Attributes:
        encoding: Character encoding of the file.

    Examples:
        ```python
        logs = MultiLineJson("logs/server_logs.jsonl")
        errors = [e for e in logs.data if e.get("level") == "ERROR"]
        ```
    """

    encoding: str = "UTF-8"

    def _read(self) -> list[dict[str, Any]]:
        """Parse each line as a JSON object.

        Returns:
            One dictionary per line.
        """
        with self.resolved_path.open("r", encoding=self.encoding) as file:
            return [json.loads(line) for line in file]


class PydanticModel(Reader[TModel]):
    """A JSON file validated into a pydantic model instance.

    Attributes:
        model: The pydantic model class (required).
        encoding: Character encoding of the file.

    Examples:
        ```python
        rig = PydanticModel("rig_output.json", model=AindVrForagingRig)
        rig.data  # AindVrForagingRig
        ```
    """

    model: type[TModel]
    encoding: str = "UTF-8"

    def _read(self) -> TModel:
        """Validate the file's JSON against the model.

        Returns:
            An instance of ``model``.
        """
        with self.resolved_path.open("r", encoding=self.encoding) as file:
            return self.model.model_validate_json(file.read())

    def _data_type(self) -> type | None:
        """Return the model class as the data type.

        Returns:
            The model class.
        """
        return self.model


class ManyPydanticModel(Reader[pd.DataFrame], Generic[TModel]):
    """A JSON-lines file validated line by line into a DataFrame.

    Attributes:
        model: The pydantic model class of each line (required).
        encoding: Character encoding of the file.
        index: Column to set as the DataFrame index.
        column_names: Mapping from original to new column names.

    Examples:
        ```python
        logs = ManyPydanticModel("logs.jsonl", model=LogEntry, index="timestamp")
        df = logs.data
        ```
    """

    model: type[TModel]
    encoding: str = "UTF-8"
    index: str | None = None
    column_names: dict[str, str] | None = None

    def _read(self) -> pd.DataFrame:
        """Validate each line against the model and build a DataFrame.

        Returns:
            One row per line.
        """
        with self.resolved_path.open("r", encoding=self.encoding) as file:
            df = pd.DataFrame([self.model.model_validate_json(line).model_dump() for line in file])
        if self.column_names is not None:
            df.rename(columns=self.column_names, inplace=True)
        if self.index is not None:
            df.set_index(self.index, inplace=True)
        return df


class SoftwareEvents(ManyPydanticModel[aind_behavior_services.data_types.SoftwareEvent]):
    """A JSON-lines file of ``SoftwareEvent`` records, indexed by ``timestamp``.

    Attributes:
        model: Defaults to ``SoftwareEvent``.
        index: Defaults to ``"timestamp"``.

    Examples:
        ```python
        rewards = SoftwareEvents("SoftwareEvents/GiveReward.json")
        rewards.data
        ```
    """

    model: type[aind_behavior_services.data_types.SoftwareEvent] = aind_behavior_services.data_types.SoftwareEvent
    index: str | None = "timestamp"
