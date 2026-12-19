"""``Metadata``: the session, rig and task models of a dataset, read from their JSON files.

A ``Metadata`` is the dataset-level identity of a session. It is generic in the three models
(``aind_behavior_services`` ``Session``, ``Rig`` and ``Task``, or subclasses), so
``ds.metadata.rig.data`` is typed as the rig model given. ``describe()`` and the renderers
show it in a block of its own, before the stream tree.
"""

import json
from typing import Any, Generic, cast

import pydantic
from aind_behavior_services.rig import Rig
from aind_behavior_services.session import Session
from aind_behavior_services.task import Task
from typing_extensions import TypeVar

from .base import DataStream, PathInput, Paths, Reader, optional
from .collection import Collection

__all__ = [
    "DEFAULT_RIG_PATH",
    "DEFAULT_SESSION_PATH",
    "DEFAULT_TASK_PATH",
    "Metadata",
    "MetadataFile",
    "TRig",
    "TSession",
    "TTask",
]

RawJson = dict[str, Any]
"""The data of a metadata file read without a model."""

TSession = TypeVar("TSession", bound=Session | RawJson, default=RawJson)
"""Type of the session data: a ``Session`` model, or the raw JSON when no model is given."""

TRig = TypeVar("TRig", bound=Rig | RawJson, default=RawJson)
"""Type of the rig data: a ``Rig`` model, or the raw JSON when no model is given."""

TTask = TypeVar("TTask", bound=Task | RawJson, default=RawJson)
"""Type of the task data: a ``Task`` model, or the raw JSON when no model is given."""

TFileData = TypeVar("TFileData", default=RawJson)

DEFAULT_SESSION_PATH = Paths("session_output.json", "session_input.json")
"""Default session file, relative to the ``Metadata`` folder: the output, else the input."""

DEFAULT_RIG_PATH = Paths("rig_output.json", "rig_input.json")
"""Default rig file, relative to the ``Metadata`` folder: the output, else the input."""

DEFAULT_TASK_PATH = Paths("tasklogic_output.json", "tasklogic_input.json")
"""Default task file, relative to the ``Metadata`` folder: the output, else the input."""


class MetadataFile(Reader[TFileData]):
    """A JSON file validated against a pydantic model, or read as raw JSON when ``model`` is None.

    A file that does not validate against the model is a load error of this stream.

    Attributes:
        model: The pydantic model class, or None for the raw JSON object.
        encoding: Character encoding of the file.
    """

    model: type[pydantic.BaseModel] | None = None
    encoding: str = "UTF-8"

    def _read(self) -> TFileData:
        """Read the file and validate it against ``model`` when there is one.

        Returns:
            An instance of ``model``, or the parsed JSON object.
        """
        with self.resolved_path.open("r", encoding=self.encoding) as file:
            text = file.read()
        if self.model is None:
            return cast(TFileData, json.loads(text))
        return cast(TFileData, self.model.model_validate_json(text))

    def _data_type(self) -> type | None:
        """Return the model class, or ``dict`` for raw JSON.

        Returns:
            The data type.
        """
        return self.model if self.model is not None else dict


class Metadata(Collection, Generic[TSession, TRig, TTask]):
    """The session, rig and task of a dataset, read from JSON files in one folder.

    Each model is a pydantic class (usually a subclass of the ``aind_behavior_services``
    ``Session``, ``Rig`` or ``Task``), or None to read that file as raw JSON (for contracts that
    predate the models). Each file path is relative to the ``Metadata`` folder and may be a
    ``Paths`` with fallbacks; the defaults read the ``*_output.json`` file, else ``*_input.json``.
    The task is optional: a pipeline without task logic reports it as absent, not as an error.

    Declare it on a ``Dataset``; ``describe()`` and the renderers show it in a separate
    ``metadata`` block before the stream tree, while ``walk()`` and ``load_all()`` include it.

    Args:
        path: The folder of the metadata files, relative to the parent.
        session: The session model, or None for raw JSON.
        rig: The rig model, or None for raw JSON.
        task: The task model, or None for raw JSON.
        session_path: The session file, relative to ``path``.
        rig_path: The rig file, relative to ``path``.
        task_path: The task file, relative to ``path``.
        name: Explicit name. Defaults to the attribute name.
        description: Description. Defaults to the class docstring.

    Examples:
        ```python
        class VrForagingDataset(Dataset):
            metadata = Metadata("behavior/Logs", session=Session, rig=AindVrForagingRig, task=AindVrForagingTaskLogic)

        ds = VrForagingDataset("path/to/session")
        ds.metadata.rig.data  # AindVrForagingRig

        # Raw JSON from files named by hand
        metadata = Metadata("behavior/Logs", rig_path="rig_input.json", task_path="tasklogic_input.json")
        ```
    """

    # Annotations only: the three files are bound per instance by ``__init__``.
    session: MetadataFile[TSession]
    rig: MetadataFile[TRig]
    task: MetadataFile[TTask]

    def __init__(
        self,
        path: PathInput | None = None,
        *,
        session: type[TSession] | None = None,
        rig: type[TRig] | None = None,
        task: type[TTask] | None = None,
        session_path: PathInput = DEFAULT_SESSION_PATH,
        rig_path: PathInput = DEFAULT_RIG_PATH,
        task_path: PathInput = DEFAULT_TASK_PATH,
        name: str | None = None,
        description: str | None = None,
    ) -> None:
        DataStream.__init__(self, path, name=name, description=description)
        files: dict[str, DataStream[Any]] = {
            "session": MetadataFile(session_path, model=_model(session, "session")),
            "rig": MetadataFile(rig_path, model=_model(rig, "rig")),
            "task": optional(MetadataFile(task_path, model=_model(task, "task"))),
        }
        self._bind_children({**files, **type(self)._declared})

    @classmethod
    def _reserved_names(cls) -> set[str]:
        """Names a child of a ``Metadata`` subclass cannot use, including the three files.

        Returns:
            The reserved names.
        """
        return super()._reserved_names() | {"session", "rig", "task"}


def _model(model: Any, role: str) -> type[pydantic.BaseModel] | None:
    """Check a model argument of ``Metadata``.

    Args:
        model: The argument.
        role: Which file it is for, used in the error message.

    Returns:
        The model, or None.

    Raises:
        TypeError: If ``model`` is neither None nor a pydantic model class.
    """
    if model is None or (isinstance(model, type) and issubclass(model, pydantic.BaseModel)):
        return model
    raise TypeError(f"Metadata {role}= must be a pydantic model class or None, got {model!r}.")
