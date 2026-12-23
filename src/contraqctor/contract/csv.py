"""``Csv``: a CSV file read into a DataFrame."""

from typing import Any

import pandas as pd

from .base import Reader

__all__ = ["Csv"]


class Csv(Reader[pd.DataFrame]):
    """A CSV file read into a pandas DataFrame.

    Attributes:
        delimiter: Delimiter character. ``None`` uses pandas' default (comma).
        strict_header: If True, the first row is the header. Otherwise no header is assumed.
        index: Column to set as the DataFrame index. ``None`` keeps the default numeric index.

    Examples:
        ```python
        positions = Csv("OperationControl/CurrentPosition.csv", index="Seconds")
        df = positions.data
        ```
    """

    delimiter: str | None = None
    strict_header: bool = True
    index: str | None = None

    def _read(self) -> pd.DataFrame:
        """Read the file into a DataFrame.

        Returns:
            The parsed CSV data.
        """
        with self.resolved_path.open("r", encoding="utf-8", newline="") as file:
            data = pd.read_csv(file, delimiter=self.delimiter, header=0 if self.strict_header else None)
        if self.index is not None:
            data.set_index(self.index, inplace=True)
        return data

    def _describe_details(self) -> dict[str, Any]:
        """Describe the columns and row count, only when the data is loaded.

        Returns:
            ``columns`` and ``n_rows``, or an empty dict when there is no data.
        """
        if not self.has_data:
            return {}
        df = self.data
        return {"columns": [str(c) for c in df.columns], "n_rows": len(df)}
