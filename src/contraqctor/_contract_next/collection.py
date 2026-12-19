"""Collections of streams: class-declared ``Collection`` / ``Dataset`` and stream aliases.

A ``Collection`` subclass declares its children as class attributes. Each instance gets its
own bound copy of every child, parented to the instance, so ``ds.behavior.rig`` is typed by
the class body and resolves its path under the instance's root.
"""

import copy
import inspect
import warnings
from typing import Any, ClassVar, Generic, Iterator, overload

import semver
from typing_extensions import Self, deprecated

from . import base as _base
from .base import DataStream, TStream

__all__ = ["Collection", "Dataset", "TStream", "alias", "deprecated_alias"]

_LIBRARY_MODULES = frozenset({__name__, _base.__name__})
_INSTANCE_ATTRIBUTES = frozenset(
    {
        "path",
        "_parent",
        "_default_name",
        "_optional",
        "_name",
        "_description",
        "_path_candidates",
        "_data",
        "_absent",
        "_chosen_path",
        "_children",
    }
)


class _AliasBase(Generic[TStream]):
    """Shared implementation of ``alias`` and ``deprecated_alias``."""

    _deprecated: ClassVar[bool] = False

    def __init__(self, target: TStream) -> None:
        if not isinstance(target, DataStream):
            raise TypeError(f"An alias target must be a stream declared in the same class, got {target!r}.")
        self._target = target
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
        return obj._children[target_attr]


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
        self.__dict__.update(state)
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

    ``version`` is a semantic version string, validated when the class is defined.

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

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Validate ``version`` as a semantic version.

        Args:
            **kwargs: Forwarded to ``super().__init_subclass__``.

        Raises:
            ValueError: If ``version`` is not a valid semantic version.
        """
        super().__init_subclass__(**kwargs)
        semver.Version.parse(cls.version)
