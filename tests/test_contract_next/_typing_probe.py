"""Static type checks for the contract core; checked by pyright, not collected by pytest."""

from pathlib import Path

from typing_extensions import assert_type

from contraqctor._contract_next.base import StreamPath

from .test_base import Echo

assert_type(Echo("x").name, str)
assert_type(Echo("x", name="n").description, str | None)
assert_type(Echo("x").resolved_path, StreamPath)
Echo("x", name=None, description=None)

x: StreamPath = Path("a")
