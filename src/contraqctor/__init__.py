from importlib.metadata import PackageNotFoundError, version

from . import contract as contract
from . import qc as qc
from . import repair as repair

try:
    __version__ = version(__name__)
except PackageNotFoundError:
    __version__ = "0.0.0"
