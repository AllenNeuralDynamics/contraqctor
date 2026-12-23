from typing import TYPE_CHECKING, Any, TypeVar, Union, final

if TYPE_CHECKING:
    from contraqctor.contract.base import DataStream
else:
    DataStream = Any  # type: ignore

# Type variables
TData = TypeVar("TData", bound=Union[Any, "_UnsetData", "ErrorOnLoad"])
"""TypeVar: Type variable bound to Union[Any, "_UnsetData", "ErrorOnLoad"] for data types."""


@final
class _UnsetData:
    """A singleton class representing unset data.

    This class implements the singleton pattern and is used as a sentinel value
    to indicate that data has not been set.

    Attributes:
        _instance: The singleton instance of this class.
    """

    _instance = None

    def __new__(cls):
        """Creates or returns the singleton instance.

        Returns:
            The singleton instance of _UnsetData.
        """
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self):
        """Returns the string representation.

        Returns:
            String representation of the unset data.
        """
        return "<UnsetData>"

    def __str__(self):
        """Returns the string representation for print().

        Returns:
            String representation of the unset data.
        """
        return "<UnsetData>"


UnsetData: Any = _UnsetData()
"""A singleton instance of _UnsetData used as a sentinel value."""


def is_unset(obj: Any) -> bool:
    """Checks if an object is the unset data sentinel.

    Args:
        obj: The object to check.

    Returns:
        True if the object is ``UnsetData``, False otherwise.
    """
    return obj is UnsetData


@final
class ErrorOnLoad:
    """A class representing data that failed to load due to an error.

    Attributes:
        datastream: The data stream that failed to load.
        error: The exception that occurred during data loading.

    This class is used to encapsulate information about data loading failures,
    allowing for graceful handling of errors in data processing workflows.
    """

    def __init__(self, data_stream: "DataStream", exception: Exception | None = None):
        self._data_stream = data_stream
        self._exception = exception

    @property
    def data_stream(self) -> "DataStream":
        """The data stream that failed to load."""
        return self._data_stream

    @property
    def exception(self) -> Exception | None:
        """The exception that occurred during data loading, if any."""
        return self._exception

    def __repr__(self):
        return f"<ErrorData stream={self.data_stream} error={self.exception}>"

    def raise_from_error(self):
        """Raises the stored error if it exists.

        Raises:
            The stored exception if it is not None.
        """
        if self.exception is not None:
            raise self.exception
