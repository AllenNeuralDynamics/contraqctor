"""Collections of streams: class-declared ``Collection`` / ``Dataset`` and stream aliases.

A ``Collection`` subclass declares its children as class attributes. Each instance gets its
own bound copy of every child, parented to the instance, so ``ds.behavior.rig`` is typed by
the class body and resolves its path under the instance's root.
"""

import copy
import inspect
import keyword
import re
import warnings
from typing import Any, ClassVar, Generic, Iterator, cast, overload

import semver
from typing_extensions import Self, deprecated

from contraqctor._typing import ErrorOnLoad

from . import base as _base
from .base import DataStream, Reader, TStream, _implicit_loading

__all__ = ["Collection", "Dataset", "DynamicCollection", "TStream", "alias", "deprecated_alias"]

_LIBRARY_MODULES = frozenset({__name__, _base.__name__})
_INSTANCE_ATTRIBUTES = _base._STATE_ATTRIBUTES | {"_children"}


class _AliasBase(Generic[TStream]):
    """Shared implementation of ``alias`` and ``deprecated_alias``."""

    _deprecated: ClassVar[bool] = False

    def __init__(self, target: TStream) -> None:
        if not isinstance(target, DataStream):
            raise TypeError(f"An alias target must be a stream declared in the same class, got {target!r}.")
        self._target: TStream = target
        self._attr_name: str | None = None

    @property
    def target(self) -> TStream:
        """The class-body stream (template) this alias points to."""
        return self._target

    def __set_name__(self, owner: type, name: str) -> None:
        """Record the attribute name of the alias.

        Args:
            owner: The class the alias is declared in.
            name: The attribute name.
        """
        self._attr_name = name

    def _bound_target(self, obj: Any) -> TStream:
        """Return the instance's bound target, warning if the alias is deprecated.

        Args:
            obj: The collection instance the alias is accessed on.

        Returns:
            The bound stream the alias points to.
        """
        target_attr = type(obj)._alias_targets[self._attr_name][0]
        if self._deprecated:
            warnings.warn(_deprecation_message(self._attr_name, target_attr), DeprecationWarning, stacklevel=3)
        return cast(TStream, obj._children[target_attr])


def _deprecation_message(alias_name: str | None, target_attr: str) -> str:
    """Build the warning text for a deprecated alias.

    Args:
        alias_name: Name of the deprecated alias.
        target_attr: Attribute the alias points to.

    Returns:
        The message.
    """
    return f"'{alias_name}' is a deprecated alias of '{target_attr}'; use '{target_attr}' instead."


class alias(_AliasBase[TStream]):
    """A second attribute name for the same bound stream.

    Args:
        target: A stream declared earlier in the same class (or a base class).

    Examples:
        ```python
        class Behavior(Collection):
            harp_manipulator = HarpDevice("HarpManipulator.harp")
            manipulator = alias(harp_manipulator)
        ```
    """

    @overload
    def __get__(self, obj: None, owner: type) -> TStream: ...
    @overload
    def __get__(self, obj: object, owner: type) -> TStream: ...
    def __get__(self, obj: object | None, owner: type | None = None) -> TStream:
        """Return the template on class access and the bound target on instance access.

        Args:
            obj: The instance, or None on class access.
            owner: The class.

        Returns:
            The target stream.
        """
        if obj is None:
            return self._target
        return self._bound_target(obj)


class deprecated_alias(_AliasBase[TStream]):
    """Like ``alias``, but flagged by the type checker and warning at runtime.

    Args:
        target: A stream declared earlier in the same class (or a base class).

    Examples:
        ```python
        class Behavior(Collection):
            harp_manipulator = HarpDevice("HarpManipulator.harp")
            manipulator = deprecated_alias(harp_manipulator)  # old attribute name
        ```
    """

    _deprecated: ClassVar[bool] = True

    @overload
    @deprecated("Deprecated alias; use the attribute it points to.")
    def __get__(self, obj: None, owner: type) -> TStream: ...
    @overload
    @deprecated("Deprecated alias; use the attribute it points to.")
    def __get__(self, obj: object, owner: type) -> TStream: ...
    def __get__(self, obj: object | None, owner: type | None = None) -> TStream:
        """Return the template on class access and the bound target on instance access.

        Instance access emits a ``DeprecationWarning``.

        Args:
            obj: The instance, or None on class access.
            owner: The class.

        Returns:
            The target stream.
        """
        if obj is None:
            return self._target
        return self._bound_target(obj)


class Collection(DataStream[list[DataStream[Any]]]):
    """A group of streams declared as class attributes.

    Every class attribute that is a stream is a declared child, in definition order (inherited
    children first). Class access returns the declared template; instance access returns the
    instance's own bound copy. A collection is always loaded: its data is its list of children.

    Args:
        path: Location relative to the parent (the root folder for a root collection).
        name: Explicit name. Defaults to the attribute name, else the class name.
        description: Description. Defaults to the class docstring.

    Examples:
        ```python
        class Behavior(Collection):
            \"\"\"Data from the Behavior modality.\"\"\"

            current_position = Csv("OperationControl/CurrentPosition.csv", index="Seconds")
            launcher_log = Text("Logs/.launcher/launcher.log")

        behavior = Behavior("session/behavior")
        behavior.current_position.data
        ```
    """

    _is_collection: ClassVar[bool] = True
    _children: dict[str, DataStream[Any]]
    _name_from_path: ClassVar[bool] = False
    _declared: ClassVar[dict[str, DataStream[Any]]] = {}
    _alias_targets: ClassVar[dict[str, tuple[str, bool]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Collect and validate the declared children and aliases of the subclass.

        Args:
            **kwargs: Forwarded to ``super().__init_subclass__``.

        Raises:
            TypeError: If an attribute collides with a library member, two children (or a child
                and an alias) share a stream name, or an alias target is not a declared child.
        """
        super().__init_subclass__(**kwargs)
        declared, aliases = cls._collect_declarations()
        cls._check_names(declared, aliases)
        cls._declared = declared
        cls._alias_targets = aliases

    @classmethod
    def _collect_declarations(cls) -> tuple[dict[str, DataStream[Any]], dict[str, tuple[str, bool]]]:
        """Collect inherited and own children and aliases, never evaluating annotations.

        Returns:
            Attribute names mapped to child templates (declared order, overrides in place), and
            alias names mapped to ``(target attribute, deprecated)``.

        Raises:
            TypeError: If an own attribute collides with a library member or an alias target
                is not a declared child.
        """
        declared: dict[str, DataStream[Any]] = {}
        aliases: dict[str, tuple[str, bool]] = {}
        for klass in reversed(cls.__mro__[1:]):
            if "_declared" in klass.__dict__:
                declared.update(klass.__dict__["_declared"])
                aliases.update(klass.__dict__["_alias_targets"])

        own = dict(cls.__dict__)
        reserved = cls._reserved_names()
        for attr, value in own.items():
            if isinstance(value, (DataStream, _AliasBase)) and attr in reserved:
                raise TypeError(
                    f"Attribute '{attr}' of {cls.__qualname__} collides with a member of {Collection.__name__}."
                )
            if attr in declared and not isinstance(value, DataStream):
                del declared[attr]
            if attr in aliases and not isinstance(value, _AliasBase):
                del aliases[attr]
            if isinstance(value, DataStream):
                declared[attr] = value

        for attr, value in own.items():
            if isinstance(value, _AliasBase):
                target_attr = next((a for a, s in declared.items() if s is value.target), None)
                if target_attr is None:
                    raise TypeError(f"The target of alias '{attr}' is not a declared child of {cls.__qualname__}.")
                aliases[attr] = (target_attr, isinstance(value, deprecated_alias))
        return declared, aliases

    @classmethod
    def _check_names(cls, declared: dict[str, DataStream[Any]], aliases: dict[str, tuple[str, bool]]) -> None:
        """Check that every child and alias has a distinct stream name.

        Args:
            declared: Attribute names mapped to child templates.
            aliases: Alias names mapped to their targets.

        Raises:
            TypeError: If two children, or a child and an alias, share a name.
        """
        seen: dict[str, str] = {}
        for attr, stream in declared.items():
            stream_name = stream._name if stream._name is not None else attr
            if stream_name in seen:
                raise TypeError(
                    f"{cls.__qualname__}: children '{seen[stream_name]}' and '{attr}' both have the name '{stream_name}'."
                )
            seen[stream_name] = attr
        for attr in aliases:
            if attr in seen:
                raise TypeError(f"{cls.__qualname__}: alias '{attr}' has the same name as child '{seen[attr]}'.")

    @classmethod
    def _reserved_names(cls) -> set[str]:
        """Names a child or alias cannot use: members of the library classes and instance state.

        Returns:
            The reserved names.
        """
        names = set(_INSTANCE_ATTRIBUTES)
        for klass in cls.__mro__:
            if klass.__module__ in _LIBRARY_MODULES:
                names.update(dir(klass))
        return names

    def __init__(
        self, path: _base.PathInput | None = None, *, name: str | None = None, description: str | None = None
    ) -> None:
        super().__init__(path, name=name, description=description)
        self._bind_children(type(self)._declared)

    def _init_state(self) -> None:
        """Create the per-instance state, including an empty child map."""
        super()._init_state()
        object.__setattr__(self, "_children", {})

    def _bind_children(self, sources: dict[str, DataStream[Any]]) -> None:
        """Clone each source stream and bind it to this instance under its attribute name.

        Args:
            sources: Attribute names mapped to the streams to clone.
        """
        children: dict[str, DataStream[Any]] = {}
        for attr, source in sources.items():
            child = source._clone()
            object.__setattr__(child, "_default_name", attr)
            child._set_parent(self)
            object.__setattr__(self, attr, child)
            children[attr] = child
        object.__setattr__(self, "_children", children)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state copied by ``copy`` and ``pickle``; children are re-bound on restore.

        Returns:
            The instance dictionary without transient state and child attributes.
        """
        state = super().__getstate__()
        for attr in self._children:
            state.pop(attr, None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the state and bind fresh copies of the children.

        Args:
            state: The state returned by ``__getstate__``.
        """
        for key, value in state.items():
            object.__setattr__(self, key, value)
        self._bind_children(self._children)

    def _clone(self) -> Self:
        """Copy the collection with freshly cloned children (settings kept, no data, no parent).

        Returns:
            The copy.
        """
        clone = copy.copy(self)
        object.__setattr__(clone, "_default_name", None)
        return clone

    def _default_description(self) -> str | None:
        """The class docstring.

        Returns:
            The cleaned docstring of the class, or None.
        """
        doc = type(self).__dict__.get("__doc__")
        return inspect.cleandoc(doc) if doc else None

    def _read(self) -> list[DataStream[Any]]:
        """Return the declared children.

        Returns:
            The bound children, in declared order.
        """
        return list(self._children.values())

    def load(self) -> Self:
        """Do nothing; a collection is always loaded.

        Returns:
            The collection.
        """
        return self

    def clear(self) -> Self:
        """Do nothing; children keep their data.

        Returns:
            The collection.
        """
        return self

    @property
    def has_data(self) -> bool:
        """Always True: a collection's data is its children."""
        return True

    @property
    def data(self) -> list[DataStream[Any]]:
        """The declared children, in declared order."""
        return list(self._children.values())

    def __iter__(self) -> Iterator[DataStream[Any]]:
        """Iterate over the declared children, in declared order.

        Returns:
            An iterator over the children.
        """
        return iter(list(self._children.values()))

    def __getitem__(self, name: str) -> DataStream[Any]:
        """Return a child by stream name, or the target of an alias by alias name.

        Args:
            name: Stream name or alias name.

        Returns:
            The bound child.

        Raises:
            KeyError: If no child or alias has that name.
        """
        for child in self._children.values():
            if child.name == name:
                return child
        target = type(self)._alias_targets.get(name)
        if target is not None:
            target_attr, is_deprecated = target
            if is_deprecated:
                warnings.warn(_deprecation_message(name, target_attr), DeprecationWarning, stacklevel=2)
            return self._children[target_attr]
        raise KeyError(f"No stream named '{name}' in '{self.resolved_name}'.")


class Dataset(Collection):
    """A versioned root collection.

    ``version`` is a semantic version string, validated when the class is defined. A dataset
    declares at most one metadata child (a ``BaseMetadata``: ``Metadata`` or ``JsonMetadata``).
    ``best_effort`` is set on an instance that ``ContractVersions.open`` opened through a range
    registered as best effort.

    Examples:
        ```python
        class VrForaging(Dataset):
            \"\"\"A VrForaging dataset.\"\"\"

            version = "1.0.0"
            behavior = Behavior("behavior")

        ds = VrForaging("path/to/session")
        ```
    """

    version: ClassVar[str] = "0.0.0"

    @property
    def best_effort(self) -> str | None:
        """Why this dataset was opened with a best-effort contract, or None.

        Set by ``ContractVersions.open`` when the version fell in a range registered with
        ``best_effort=``; reported by ``describe()`` next to ``version``.
        """
        return self.__dict__.get("_best_effort")

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Validate ``version`` as a semantic version.

        Args:
            **kwargs: Forwarded to ``super().__init_subclass__``.

        Raises:
            ValueError: If ``version`` is not a valid semantic version.
            TypeError: If more than one metadata child is declared.
        """
        super().__init_subclass__(**kwargs)
        semver.Version.parse(cls.version)
        from .metadata import BaseMetadata

        metadata = [attr for attr, child in cls._declared.items() if isinstance(child, BaseMetadata)]
        if len(metadata) > 1:
            raise TypeError(f"{cls.__qualname__} declares more than one metadata: {metadata}.")


class _DynamicState:
    """Declarations of ``DynamicCollection`` per-instance indexes.

    Kept on a plain (non-dataclass) base so they are not taken for dataclass fields.
    """

    _child_index: dict[str, Any]
    _attr_index: dict[str, Any]


def _attribute_form(name: str) -> str:
    """Return the snake_case attribute form of a child name.

    ``_`` is inserted at lower-or-digit-to-upper and acronym-to-word boundaries (digits stay with
    the word before them: ``IOPort2State`` -> ``io_port2_state``), the result is lowercased
    and non-identifier characters become ``_`` (``FaceCamera`` -> ``face_camera``).

    Args:
        name: The child's stream name.

    Returns:
        The attribute form; it may still not be a valid identifier.
    """
    snake = re.sub(r"([a-z\d])([A-Z])", r"\1_\2", name)
    snake = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", snake)
    return re.sub(r"\W", "_", snake.lower())


class DynamicCollection(Reader[list[TStream]], _DynamicState, Generic[TStream]):
    """A collection whose children are discovered when it is loaded.

    Subclasses declare settings as fields and implement ``_read() -> list[TStream]``. After a
    successful read each child gets this collection as parent. Children are reachable by name
    (``collection["FaceCamera"]``) and by the snake_case form of their name
    (``collection.face_camera``); accessing them, or iterating, loads the collection implicitly.
    An errored or absent collection iterates as empty.
    """

    _is_collection = True
    _TRANSIENT = (*DataStream._TRANSIENT, "_child_index", "_attr_index")

    def _reset_cache(self) -> None:
        """Forget cached children and their name indexes along with the rest of the cache."""
        super()._reset_cache()
        object.__setattr__(self, "_child_index", {})
        object.__setattr__(self, "_attr_index", {})

    def load(self) -> Self:
        """Read the children, then index them by name and attribute form and parent them.

        Duplicate names or attribute forms are recorded as an ``ErrorOnLoad(ValueError)``.

        Returns:
            The collection, for chaining.
        """
        super().load()
        if self.has_data:
            try:
                self._index_children(self._data)
            except (TypeError, ValueError) as exc:
                self._reset_cache()
                object.__setattr__(self, "_data", ErrorOnLoad(cast(Any, self), exception=exc))
        return self

    def _index_children(self, children: Any) -> None:
        """Validate the children read by ``_read``, index them and set their parent.

        Args:
            children: The value returned by ``_read``.

        Raises:
            TypeError: If ``children`` is not a list of streams.
            ValueError: If two children share a name or an attribute form.
        """
        if not isinstance(children, list) or not all(isinstance(c, DataStream) for c in children):
            raise TypeError(f"{type(self).__name__}._read() must return a list of streams.")
        by_name: dict[str, DataStream[Any]] = {}
        for child in children:
            if child.name in by_name:
                raise ValueError(f"Duplicate child name '{child.name}' in '{self.resolved_name}'.")
            by_name[child.name] = child
        by_attr: dict[str, DataStream[Any]] = {}
        for name, child in by_name.items():
            attr = _attribute_form(name)
            if not self._is_free_attribute(attr):
                continue
            if attr in by_attr:
                raise ValueError(
                    f"Children '{by_attr[attr].name}' and '{name}' of '{self.resolved_name}' "
                    f"share the attribute name '{attr}'."
                )
            by_attr[attr] = child
        for child in children:
            child._set_parent(self)
        object.__setattr__(self, "_child_index", by_name)
        object.__setattr__(self, "_attr_index", by_attr)

    def _is_free_attribute(self, attr: str) -> bool:
        """Whether a child can be reached as attribute ``attr``.

        Args:
            attr: Attribute form of a child name.

        Returns:
            False for non-identifiers, keywords, private names and existing members.
        """
        return (
            attr.isidentifier()
            and not keyword.iskeyword(attr)
            and not attr.startswith("_")
            and not hasattr(type(self), attr)
            and attr not in self.__dict__
            and attr not in getattr(type(self), "__dataclass_fields__", {})
        )

    def _loaded_children(self) -> list[TStream]:
        """Return the children, loading implicitly when allowed.

        Returns:
            The children; empty when the collection errored or is absent.

        Raises:
            ValueError: If the collection is not loaded and implicit loading is disabled.
        """
        if not (self.has_data or self.has_error or self.is_absent):
            if not _implicit_loading.get():
                raise ValueError("Data has not been loaded yet.")
            self.load()
        return list(self._data) if self.has_data else []

    def __iter__(self) -> Iterator[TStream]:
        """Iterate over the children, loading implicitly.

        Under ``implicit_loading(False)`` an unloaded collection is not loaded and has no
        children, so ``walk()`` and ``collect_errors()`` never raise or load.

        Returns:
            An iterator over the children; empty when errored, absent, or unloaded without implicit loading.
        """
        if not (self.has_data or self.has_error or self.is_absent or _implicit_loading.get()):
            return iter(())
        return iter(self._loaded_children())

    def __getitem__(self, name: str) -> TStream:
        """Return a child by name, loading implicitly.

        Args:
            name: The child's stream name.

        Returns:
            The child.

        Raises:
            KeyError: If there is no child with that name.
        """
        self._loaded_children()
        try:
            return cast(TStream, self._child_index[name])
        except KeyError:
            state = " (the collection failed to load)" if self.has_error else ""
            raise KeyError(f"No child named '{name}' in '{self.resolved_name}'{state}.") from None

    def __getattr__(self, name: str) -> TStream:
        """Return a child by the attribute form of its name, loading implicitly.

        Names starting with ``_``, fields and class members raise ``AttributeError`` immediately,
        without loading, so ``copy``, ``pickle`` and attribute probes never trigger a load.

        Args:
            name: Attribute form of a child name.

        Returns:
            The child.

        Raises:
            AttributeError: If no child has that attribute form.
        """
        cls = type(self)
        if name.startswith("_") or name in getattr(cls, "__dataclass_fields__", {}) or hasattr(cls, name):
            raise AttributeError(f"'{cls.__name__}' object has no attribute '{name}'")
        try:
            self._loaded_children()
        except ValueError as exc:
            raise AttributeError(f"'{cls.__name__}' object has no attribute '{name}' (not loaded)") from exc
        try:
            return cast(TStream, self._attr_index[name])
        except KeyError:
            state = " (the collection failed to load)" if self.has_error else ""
            raise AttributeError(f"'{cls.__name__}' object has no attribute or child '{name}'{state}") from None

    def __dir__(self) -> list[str]:
        """List members and the attribute forms of loaded children; does not load.

        Returns:
            Sorted attribute names.
        """
        return sorted(set(super().__dir__()) | set(self._attr_index))
