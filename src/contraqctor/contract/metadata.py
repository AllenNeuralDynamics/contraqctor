"""Dataset metadata: the session, rig and task files of a dataset.

``BaseMetadata`` owns what every kind of metadata shares: the three files, their default paths
(``*_output.json``, else ``*_input.json``), the optional task file, and ``.json`` on each file
(the raw parsed object, readable even when model validation fails). Two kinds exist:

- ``Metadata[TSession, TRig, TTask]`` validates each file against a pydantic model, so
  ``ds.metadata.rig.data`` is typed as the rig model given.
- ``JsonMetadata`` reads each file as raw JSON (``.data`` is the dict), for contracts that
  predate the models.

Either is declared on a ``Dataset``; ``describe()`` and the renderers show it in a block of its
own, before the stream tree, and ``ContractVersions`` reads the dataset version from it.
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
    "BaseMetadata",
    "JsonMetadata",
    "Metadata",
    "MetadataFile",
    "TRig",
    "TSession",
    "TTask",
]

RawJson = dict[str, Any]
"""The raw parsed content of a metadata file."""

TSession = TypeVar("TSession", bound=Session)
"""Type of the session model."""

TRig = TypeVar("TRig", bound=Rig)
"""Type of the rig model."""

TTask = TypeVar("TTask", bound=Task)
"""Type of the task model."""

TFileData = TypeVar("TFileData", default=RawJson)

DEFAULT_SESSION_PATH = Paths("session_output.json", "session_input.json")
"""Default session file, relative to the metadata folder: the output, else the input."""

DEFAULT_RIG_PATH = Paths("rig_output.json", "rig_input.json")
"""Default rig file, relative to the metadata folder: the output, else the input."""

DEFAULT_TASK_PATH = Paths("tasklogic_output.json", "tasklogic_input.json")
"""Default task file, relative to the metadata folder: the output, else the input."""

_ROLES = ("session", "rig", "task")


class _MetadataFileState:
    """Declaration of the ``MetadataFile`` raw JSON cache.

    Kept on a plain (non-dataclass) base so it is not taken for a dataclass field.
    """

    _json: Any


_UNREAD = object()


class MetadataFile(Reader[TFileData], _MetadataFileState):
    """A JSON metadata file: ``.json`` is the raw object, ``.data`` the validated model (or the raw object).

    ``.json`` is read once and cached until ``load()`` or ``clear()``; it does not depend on
    validation, so it stays readable when the file does not validate against ``model``. A
    validation failure is a load error of this stream.

    Attributes:
        model: The pydantic model class, or None for ``.data`` to be the raw object.
        encoding: Character encoding of the file.
    """

    model: type[pydantic.BaseModel] | None = None
    encoding: str = "UTF-8"

    _TRANSIENT = (*Reader._TRANSIENT, "_json")

    def _reset_cache(self) -> None:
        """Forget the raw JSON along with the rest of the cache."""
        super()._reset_cache()
        object.__setattr__(self, "_json", _UNREAD)

    def _has_cache(self) -> bool:
        """Whether the stream holds data, an error, absence, a chosen candidate or the raw JSON.

        Returns:
            True if ``_reset_cache`` would change anything.
        """
        return super()._has_cache() or self._json is not _UNREAD

    @property
    def json(self) -> RawJson:
        """The raw parsed content of the file; read on first access and cached.

        Raises:
            OSError: If the file cannot be read.
            ValueError: If the file is not valid JSON.
        """
        if self._json is _UNREAD:
            with self.resolved_path.open("r", encoding=self.encoding) as file:
                object.__setattr__(self, "_json", json.load(file))
        return cast(RawJson, self._json)

    def _read(self) -> TFileData:
        """Validate ``.json`` against ``model`` when there is one.

        Validation runs in JSON mode, as for a file read with ``model_validate_json``, so values
        that only JSON mode coerces (for example enum dictionary keys written as strings) load.

        Returns:
            An instance of ``model``, or the raw object.
        """
        if self.model is None:
            return cast(TFileData, self.json)
        return cast(TFileData, self.model.model_validate_json(json.dumps(self.json)))

    def _data_type(self) -> type | None:
        """Return the model class, or ``dict`` for raw JSON.

        Returns:
            The data type.
        """
        return self.model if self.model is not None else dict


class BaseMetadata(Collection):
    """The session, rig and task files of a dataset, in one folder.

    Each file path is relative to the metadata folder and may be a ``Paths`` with fallbacks; the
    defaults read the ``*_output.json`` file, else ``*_input.json``. The task file is always
    optional: a pipeline without task logic reports it as absent, not as an error. Every file
    has ``.json``, the raw parsed object, so code typed against ``BaseMetadata`` works with any
    kind of metadata.

    Use ``Metadata`` (validated models) or ``JsonMetadata`` (raw JSON); subclasses may declare
    extra files. The names ``session``, ``rig`` and ``task`` are reserved.

    Args:
        path: The folder of the metadata files, relative to the parent.
        session_path: The session file, relative to ``path``.
        rig_path: The rig file, relative to ``path``.
        task_path: The task file, relative to ``path``.
        name: Explicit name. Defaults to the attribute name.
        description: Description. Defaults to the class docstring.
    """

    # Annotations only: the three files are bound per instance by ``__init__``.
    session: MetadataFile[Any]
    rig: MetadataFile[Any]
    task: MetadataFile[Any]

    def __init__(
        self,
        path: PathInput | None = None,
        *,
        session_path: PathInput = DEFAULT_SESSION_PATH,
        rig_path: PathInput = DEFAULT_RIG_PATH,
        task_path: PathInput = DEFAULT_TASK_PATH,
        name: str | None = None,
        description: str | None = None,
    ) -> None:
        self._init_files(
            path,
            {"session": session_path, "rig": rig_path, "task": task_path},
            {role: None for role in _ROLES},
            name=name,
            description=description,
        )

    def _init_files(
        self,
        path: PathInput | None,
        paths: dict[str, PathInput],
        models: dict[str, type[pydantic.BaseModel] | None],
        *,
        name: str | None,
        description: str | None,
    ) -> None:
        """Bind the three files (the task one optional) and any declared extra files.

        Args:
            path: The folder of the metadata files.
            paths: The file path of each role.
            models: The model of each role, or None for raw JSON.
            name: Explicit name.
            description: Description.
        """
        DataStream.__init__(self, path, name=name, description=description)
        files: dict[str, DataStream[Any]] = {
            role: MetadataFile(paths[role], model=_model(models[role], role)) for role in _ROLES
        }
        files["task"] = optional(files["task"])
        self._bind_children({**files, **type(self)._declared})

    @classmethod
    def _reserved_names(cls) -> set[str]:
        """Names a child of a metadata subclass cannot use, including the three files.

        Returns:
            The reserved names.
        """
        return super()._reserved_names() | set(_ROLES)


class JsonMetadata(BaseMetadata):
    """Metadata read as raw JSON: ``.data`` of each file is the parsed dict.

    For contract versions that predate the pydantic models.

    Examples:
        ```python
        class OldDataset(Dataset):
            metadata = JsonMetadata(
                "behavior/Logs",
                session_path="session_input.json",
                rig_path="rig_input.json",
                task_path="tasklogic_input.json",
            )

        ds = OldDataset("path/to/session")
        ds.metadata.rig.data["rig_name"]
        ```
    """

    session: MetadataFile[RawJson]
    rig: MetadataFile[RawJson]
    task: MetadataFile[RawJson]


class Metadata(BaseMetadata, Generic[TSession, TRig, TTask]):
    """Metadata validated against pydantic models: ``.data`` of each file is the model instance.

    The models are usually subclasses of the ``aind_behavior_services`` ``Session``, ``Rig`` and
    ``Task``. A file that does not validate is a load error of that file; its ``.json`` stays
    readable.

    Args:
        path: The folder of the metadata files, relative to the parent.
        session: The session model.
        rig: The rig model.
        task: The task model.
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
        ds.metadata.rig.data   # AindVrForagingRig
        ds.metadata.rig.json   # the raw dict, even if validation failed
        ```
    """

    session: MetadataFile[TSession]
    rig: MetadataFile[TRig]
    task: MetadataFile[TTask]

    def __init__(  # pyright: ignore[reportInconsistentConstructor]
        self,
        path: PathInput | None = None,
        *,
        session: type[TSession],
        rig: type[TRig],
        task: type[TTask],
        session_path: PathInput = DEFAULT_SESSION_PATH,
        rig_path: PathInput = DEFAULT_RIG_PATH,
        task_path: PathInput = DEFAULT_TASK_PATH,
        name: str | None = None,
        description: str | None = None,
    ) -> None:
        self._init_files(
            path,
            {"session": session_path, "rig": rig_path, "task": task_path},
            {"session": _required(session, "session"), "rig": _required(rig, "rig"), "task": _required(task, "task")},
            name=name,
            description=description,
        )


def _required(model: Any, role: str) -> type[pydantic.BaseModel]:
    """Check a required model argument of ``Metadata``.

    Args:
        model: The argument.
        role: Which file it is for, used in the error message.

    Returns:
        The model.

    Raises:
        TypeError: If ``model`` is not a pydantic model class.
    """
    checked = _model(model, role)
    if checked is None:
        raise TypeError(f"Metadata {role}= must be a pydantic model class; use JsonMetadata for raw JSON.")
    return checked


def _model(model: Any, role: str) -> type[pydantic.BaseModel] | None:
    """Check a model argument.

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
    raise TypeError(f"Metadata {role}= must be a pydantic model class, got {model!r}.")
