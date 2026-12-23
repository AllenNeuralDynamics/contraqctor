"""``Text``: a text file read as a single string."""

from .base import Reader

__all__ = ["Text"]


class Text(Reader[str]):
    """A text file read as a single string.

    Attributes:
        encoding: Character encoding of the file.

    Examples:
        ```python
        readme = Text("README.md")
        content = readme.data
        ```
    """

    encoding: str = "UTF-8"

    def _read(self) -> str:
        """Read the file into a string.

        Returns:
            The contents of the file.
        """
        with self.resolved_path.open("r", encoding=self.encoding) as file:
            return file.read()
