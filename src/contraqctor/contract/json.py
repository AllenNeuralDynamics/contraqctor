"""JSON streams: single objects, JSON lines, and pydantic-validated models."""

import json
from typing import Any, Generic, get_args

import aind_behavior_services.data_types
import pandas as pd
import pydantic
from typing_extensions import TypeVar

from .base import Reader

__all__ = ["Json", "MultiLineJson", "PydanticModel", "ManyPydanticModel", "SoftwareEvents"]

TModel = TypeVar("TModel", bound=pydantic.BaseModel)
TEventData = TypeVar("TEventData", default=Any)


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
        index: Column (or, with ``as_models``, model field) to set as the DataFrame index.
        column_names: Mapping from original to new column names.
        as_models: If True, keep the parsed model instances in a single ``model_column``
            column instead of dumping their fields into one column each.
        model_column: Name of the column holding the instances when ``as_models`` is True.

    Examples:
        ```python
        logs = ManyPydanticModel("logs.jsonl", model=LogEntry, index="timestamp")
        df = logs.data

        entries = ManyPydanticModel("logs.jsonl", model=LogEntry, index="timestamp", as_models=True)
        entries.data["model"].iloc[0]  # LogEntry
        ```
    """

    model: type[TModel]
    encoding: str = "UTF-8"
    index: str | None = None
    column_names: dict[str, str] | None = None
    as_models: bool = False
    model_column: str = "model"

    def _read(self) -> pd.DataFrame:
        """Validate each line against the model and build a DataFrame.

        Returns:
            One row per line.
        """
        with self.resolved_path.open("r", encoding=self.encoding) as file:
            models = [self.model.model_validate_json(line) for line in file]
        if self.as_models:
            index = None
            if self.index is not None:
                index = pd.Index([getattr(m, self.index) for m in models], name=self.index)
            return pd.DataFrame({self.model_column: pd.Series(models, index=index, dtype=object)})
        df = pd.DataFrame([m.model_dump() for m in models])
        if self.column_names is not None:
            df.rename(columns=self.column_names, inplace=True)
        if self.index is not None:
            df.set_index(self.index, inplace=True)
        return df


class SoftwareEvents(
    ManyPydanticModel[aind_behavior_services.data_types.SoftwareEvent[TEventData]], Generic[TEventData]
):
    """A JSON-lines file of ``SoftwareEvent`` records, indexed by ``timestamp``.

    Subscripting the class with a payload model, ``SoftwareEvents[Reward](...)``, parses each
    event as ``SoftwareEvent[Reward]`` so ``data`` is validated into a ``Reward`` instance.

    Attributes:
        model: Defaults to ``SoftwareEvent`` (or ``SoftwareEvent[T]`` for ``SoftwareEvents[T]``).
        index: Defaults to ``"timestamp"``.

    Examples:
        ```python
        rewards = SoftwareEvents("SoftwareEvents/GiveReward.json")
        rewards.data

        typed = SoftwareEvents[Reward]("SoftwareEvents/GiveReward.json", as_models=True)
        typed.data["model"].iloc[0].data  # Reward
        ```
    """

    model: type[aind_behavior_services.data_types.SoftwareEvent[TEventData]] = (
        aind_behavior_services.data_types.SoftwareEvent
    )
    index: str | None = "timestamp"

    def __setattr__(self, name: str, value: Any) -> None:
        """Pick up the payload type of ``SoftwareEvents[T](...)`` as ``model = SoftwareEvent[T]``.

        Args:
            name: Attribute name.
            value: Attribute value.
        """
        super().__setattr__(name, value)
        if name == "__orig_class__" and self.model is aind_behavior_services.data_types.SoftwareEvent:
            args = get_args(value)
            if args and args[0] is not Any:
                self.model = aind_behavior_services.data_types.SoftwareEvent[args[0]]
