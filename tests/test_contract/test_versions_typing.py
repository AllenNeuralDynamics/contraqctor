"""Typing case for ``ContractVersions``: the registry's type is inferred from its ranges.

Checked statically with ``uvx pyright@latest tests/test_contract/test_versions_typing.py``;
``assert_type`` is a no-op at runtime, so pytest only checks the code runs.
"""

from typing_extensions import assert_type

from contraqctor.contract import ContractVersions, Dataset, VersionRange


class A(Dataset):
    version = "1.0.0"


class B(Dataset):
    version = "0.1.0"


def test_open_is_the_union_of_the_ranges(tmp_path):
    versions = ContractVersions(VersionRange(">=1", A), VersionRange("<1", B))
    assert_type(versions, ContractVersions[A | B])
    assert_type(versions.open(tmp_path), A | B)
    assert_type(versions.resolve("0.5"), type[A] | type[B])
    assert_type(versions.latest, type[A] | type[B])
    assert_type(VersionRange(">=1", A), VersionRange[A])
    assert type(versions.open(tmp_path, version="0.5")) is B
