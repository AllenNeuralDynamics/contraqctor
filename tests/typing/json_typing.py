"""Type-level tests for the pydantic JSON readers, checked by pyright (not collected by pytest)."""

from typing import Any

import pandas as pd
import pydantic
from aind_behavior_services.data_types import SoftwareEvent
from typing_extensions import assert_type

from contraqctor.contract.json import SoftwareEvents


class Reward(pydantic.BaseModel):
    """Fake event payload."""

    amount: float


typed = SoftwareEvents[Reward]("e.json", as_models=True)
assert_type(typed, SoftwareEvents[Reward])
assert_type(typed.model, type[SoftwareEvent[Reward]])
assert_type(typed.data, pd.DataFrame)
assert_type(SoftwareEvents("e.json").model, type[SoftwareEvent[Any]])
SoftwareEvents("e.json", as_models="yes")  # pyright: ignore[reportArgumentType]
