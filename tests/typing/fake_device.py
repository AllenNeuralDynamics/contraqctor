"""Plain module standing in for a generated Harp device package."""

from typing import Any

from harp.protocol import RegisterBase


class AnalogData(RegisterBase[Any]):
    """Fake register."""


DEVICE_NAME: str = "Fake"
WHO_AM_I: int = 1
REGISTER_MAP: dict[int, type[RegisterBase[Any]]] = {44: AnalogData}
