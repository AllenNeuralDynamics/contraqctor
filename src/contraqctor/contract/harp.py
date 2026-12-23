"""Harp devices: ``HarpDevice`` (a dynamic collection of registers) and ``HarpRegister``.

A ``HarpDevice`` reads a Harp dataset folder through ``harp.data``. The registers come from a
device module: one passed as ``module`` (for example a generated device package), or one built
from the device's ``device.yml``, located by ``device_yml_hint``.
"""

import dataclasses
import io
import logging
import os
import pathlib
from functools import cache
from typing import TYPE_CHECKING, Annotated, Any, Dict, Generic, List, Literal, Optional, Protocol, Union, cast

import harp.data
import pandas as pd
import requests
import yaml
from harp.data import DatasetReader, open_dataset
from harp.device import core
from harp.device.schema import create_device_module, parse_device_schema
from harp.protocol import RegisterBase
from pydantic import AnyHttpUrl, BaseModel, Field
from typing_extensions import TypeAliasType, TypeVar

from .base import DataStream, Reader, StreamPath, local_file, resolve_path
from .collection import DynamicCollection

if TYPE_CHECKING:
    from harp.device.schema._model import DeviceModel

__all__ = [
    "DeviceModuleLike",
    "DeviceYmlByFile",
    "DeviceYmlByRegister0",
    "DeviceYmlByUrl",
    "DeviceYmlByWhoAmI",
    "DeviceYmlSource",
    "HarpDevice",
    "HarpRegister",
    "SchemaDeviceModule",
    "TModule",
    "fetch_who_am_i_list",
    "fetch_yml_from_who_am_i",
]

logger = logging.getLogger("contraqctor.contract")


class DeviceModuleLike(Protocol):
    """What ``HarpDevice`` needs from a device module.

    A generated device package (a plain module) and a module built by
    ``harp.device.schema.create_device_module`` both satisfy it.
    """

    DEVICE_NAME: str
    WHO_AM_I: int
    REGISTER_MAP: dict[int, type[RegisterBase[Any]]]


class SchemaDeviceModule(DeviceModuleLike, Protocol):
    """A device module built from a ``device.yml``: its register classes exist only at runtime."""

    def __getattr__(self, name: str) -> Any:
        """Return a register or payload class of the module by name.

        Args:
            name: Name of the member.

        Returns:
            The member.
        """
        ...


TModule = TypeVar("TModule", bound=DeviceModuleLike, default=SchemaDeviceModule)
"""Type variable for the device module of a ``HarpDevice``."""


class HarpRegister(Reader[pd.DataFrame]):
    """One register of a ``HarpDevice``, read into a DataFrame through the device's dataset reader.

    Registers are built by their ``HarpDevice`` when it loads; they have no declared path, and
    their ``resolved_path`` is their own ``<DeviceName>_<address>.bin`` file in the device folder.
    They inherit ``keep_type``, ``decode_enums`` and ``demux_bit_masks`` from the device and may
    change them afterwards (which clears their cached data).

    Attributes:
        register_class: The ``harp.protocol`` register class (carries ``address``, ``payload_type``).
        keep_type: Whether to include the ``message_type`` column.
        decode_enums: Whether to decode group mask values as ``pd.Categorical``.
        demux_bit_masks: Whether to expand bit mask registers into one boolean column per flag.
            False keeps a single integer ``value`` column.
    """

    register_class: type[RegisterBase[Any]]
    keep_type: bool = True
    decode_enums: bool = True
    demux_bit_masks: bool = False

    def _device(self) -> "HarpDevice[Any]":
        """Return the device this register belongs to.

        Returns:
            The parent device.

        Raises:
            ValueError: If the register is not attached to a ``HarpDevice``.
        """
        parent = self.parent
        if not isinstance(parent, HarpDevice):
            raise ValueError(f"Register '{self.resolved_name}' is not attached to a HarpDevice.")
        return parent

    @property
    def resolved_path(self) -> StreamPath:
        """The register's own data file inside the device folder.

        The file the device's dataset reader found for the register's address (the first one
        when the register was logged in several chunks); when there is none, the file the
        Harp format expects, ``<DeviceName>_<address>.bin``. Never loads the device.

        Raises:
            ValueError: If the register is not attached to a ``HarpDevice``.
        """
        device = self._device()
        folder = device._folder()
        reader = device._dataset_reader
        address = self.register_class.address
        if reader is None:
            module = device._device_module or device.module
            device_name = getattr(module, "DEVICE_NAME", None) if module is not None else None
            if not device_name:
                return folder
            return folder / f"{device_name}_{address}.bin"
        files = reader.paths.get(address)
        if files:
            return folder / files[0].name
        return folder / f"{reader.name}_{address}.bin"

    def exists(self) -> bool:
        """Whether the device dataset has a data file for this register.

        Returns:
            True if the register's address has at least one file in the dataset.
        """
        return self.register_class.address in self._device().dataset_reader.paths

    def _read(self) -> pd.DataFrame:
        """Read the register's data from the device dataset.

        Returns:
            The register's data.

        Raises:
            FileNotFoundError: If the register has no data file in the dataset.
        """
        reader = self._device().dataset_reader
        # harp.data returns an empty frame for a register with no file; a missing register is
        # reported as a load error instead.
        if self.register_class.address not in reader.paths:
            raise FileNotFoundError(
                f"No data file found for register '{self.resolved_name}': expected '{self.resolved_path}'."
            )
        return reader.read(
            self.register_class,
            keep_type=self.keep_type,
            decode_enums=self.decode_enums,
            demux_bit_masks=self.demux_bit_masks,
        )

    def _describe_details(self) -> dict[str, Any]:
        """The register's address.

        Returns:
            ``{"address": ...}``.
        """
        return {"address": self.register_class.address}


class _DeviceYmlSource(BaseModel):
    """Base class for device YAML file sources.

    Abstract base model for different methods of obtaining device YAML files.

    Attributes:
        method: The method used to obtain the device YAML file.
    """

    method: str


class DeviceYmlByWhoAmI(_DeviceYmlSource):
    """Device YAML source that finds the file using WhoAmI value.

    Specifies that the device YAML should be obtained by looking up a device
    by its WhoAmI identifier.

    Attributes:
        method: Fixed as "whoami".
        who_am_i: The WhoAmI value of the device (0-9999).
    """

    method: Literal["whoami"] = "whoami"  # pyright: ignore[reportIncompatibleVariableOverride]
    who_am_i: Annotated[int, Field(ge=0, le=9999, description="WhoAmI value")]


class DeviceYmlByFile(_DeviceYmlSource):
    """Device YAML source that specifies a file path.

    Specifies that the device YAML should be loaded from a local file path.

    Attributes:
        method: Fixed as "file".
        path: Optional path to the device YAML file. If None, ``device.yml`` in the device folder.
    """

    method: Literal["file"] = "file"  # pyright: ignore[reportIncompatibleVariableOverride]
    path: Optional[os.PathLike | str] = Field(default=None, description="Path to the device yml file")


class DeviceYmlByUrl(_DeviceYmlSource):
    """Device YAML source that fetches from a URL.

    Specifies that the device YAML should be downloaded from a URL.

    Attributes:
        method: Fixed as "http".
        url: HTTP URL to download the device YAML file from.
    """

    method: Literal["http"] = "http"  # pyright: ignore[reportIncompatibleVariableOverride]
    url: AnyHttpUrl = Field(description="URL to the device yml file")


class DeviceYmlByRegister0(_DeviceYmlSource):
    """Device YAML source that infers from register 0 file.

    Specifies that the device YAML should be determined by finding and reading
    the WhoAmI value from register 0 files.

    Attributes:
        method: Fixed as "register0".
        register0_glob_pattern: List of glob patterns to locate register 0 files.
    """

    method: Literal["register0"] = "register0"  # pyright: ignore[reportIncompatibleVariableOverride]
    register0_glob_pattern: List[str] = Field(
        default=["*_0.bin", "*whoami*.bin"],
        min_length=1,
        description="Glob pattern to match the WhoAmI (0) register file",
    )


if TYPE_CHECKING:
    DeviceYmlSource = Union[DeviceYmlByWhoAmI, DeviceYmlByFile, DeviceYmlByUrl, DeviceYmlByRegister0]
else:
    DeviceYmlSource: TypeAliasType = Annotated[
        DeviceYmlByWhoAmI | DeviceYmlByFile | DeviceYmlByUrl | DeviceYmlByRegister0, Field(discriminator="method")
    ]


def _resolve_device_yml(hint: DeviceYmlSource, folder: StreamPath) -> bytes:
    """Obtain the device YAML content from the configured source.

    Args:
        hint: Where to find the device YAML.
        folder: The device dataset folder.

    Returns:
        bytes: The device YAML content.

    Raises:
        FileNotFoundError: If required files cannot be found.
        ValueError: If there are issues with the device YAML configuration.
    """
    match hint:
        case DeviceYmlByWhoAmI(who_am_i=who_am_i):
            # If WhoAmI is provided we xref it to the device list to find the correct device.yml
            return _fetch_yml_bytes_from_who_am_i(who_am_i, "main")

        case DeviceYmlByRegister0(register0_glob_pattern=glob_pattern):
            # If we are allowed to infer the WhoAmI, we try to find it
            _reg_0_hint: List[StreamPath] = []
            for pattern in glob_pattern:
                _reg_0_hint.extend(folder.glob(pattern))
            if len(_reg_0_hint) == 0:
                raise FileNotFoundError(
                    "File corresponding to WhoAmI register not found given the provided glob patterns."
                )
            # We read the first message of the file to get the WhoAmI value
            device_hint = int(harp.data.read(_reg_0_hint[0].read_bytes())["value"].iloc[0])
            return _fetch_yml_bytes_from_who_am_i(device_hint, "main")

        case DeviceYmlByFile(path=path):
            # If a device.yml is provided we trivially pass it to the reader
            if path is None:
                return resolve_path(folder, pathlib.PurePath("device.yml")).read_bytes()
            return pathlib.Path(path).read_bytes()

        case DeviceYmlByUrl(url=url):
            # If a device.yml URL is provided we fetch it and pass it to the reader
            return _fetch_yml_bytes_from_url(str(url))

        case _:
            raise ValueError("Invalid device yml hint")


def fetch_yml_from_who_am_i(who_am_i: int, release: str = "main") -> io.BytesIO:
    """Fetch a device YAML file based on its WhoAmI identifier.

    Looks up the device in the WhoAmI registry and downloads its YAML file.

    Args:
        who_am_i: WhoAmI identifier of the device.
        release: Git branch or tag to use for fetching the YAML file.

    Returns:
        io.BytesIO: Memory buffer containing the device YAML content.

    Raises:
        KeyError: If the WhoAmI identifier is not found in the registry.
        ValueError: If required repository information is missing or YAML file cannot be found.
    """
    return io.BytesIO(_fetch_yml_bytes_from_who_am_i(who_am_i, release))


@cache
def _fetch_yml_bytes_from_who_am_i(who_am_i: int, release: str) -> bytes:
    """Fetch the content of a device YAML file based on its WhoAmI identifier.

    Results are cached per ``(who_am_i, release)`` for the lifetime of the process.
    Always call it with both arguments positionally, as ``functools.cache`` keys on
    the arguments as passed.
    Failed fetches raise and are therefore not cached.

    Args:
        who_am_i: WhoAmI identifier of the device.
        release: Git branch or tag to use for fetching the YAML file.

    Returns:
        bytes: The device YAML content.
    """
    try:
        device = fetch_who_am_i_list()[who_am_i]
    except KeyError as e:
        raise KeyError(f"WhoAmI {who_am_i} not found in whoami.yml") from e

    repository_url = device.get("repositoryUrl", None)

    if repository_url is None:
        raise ValueError("Device's repositoryUrl not found in whoami.yml")

    _repo_hint_paths = [
        "{repository_url}/{release}/device.yml",
        "{repository_url}/{release}/software/bonsai/device.yml",
    ]

    for hint in _repo_hint_paths:
        url = hint.format(repository_url=repository_url, release=release)
        if "github.com" in url:
            url = url.replace("github.com", "raw.githubusercontent.com")
        response = requests.get(url, allow_redirects=True, timeout=5)
        if response.status_code == 200:
            return response.content

    raise ValueError("device.yml not found in any repository")


@cache
def _fetch_yml_bytes_from_url(url: str) -> bytes:
    """Fetch the content of a device YAML file from a URL.

    Results are cached per URL for the lifetime of the process.
    Failed fetches raise and are therefore not cached.

    Args:
        url: HTTP URL to download the device YAML file from.

    Returns:
        bytes: The device YAML content.
    """
    response = requests.get(url, allow_redirects=True, timeout=5)
    response.raise_for_status()
    return response.content


@cache
def fetch_who_am_i_list(
    url: str = "https://raw.githubusercontent.com/harp-tech/whoami/main/whoami.yml",
) -> Dict[int, Any]:
    """Fetch and parse the Harp WhoAmI registry.

    Downloads and parses the WhoAmI registry YAML file from GitHub.
    Results are cached for efficiency.

    Args:
        url: URL to the WhoAmI registry YAML file.

    Returns:
        Dict[int, Any]: Dictionary mapping WhoAmI identifiers to device information.
    """
    response = requests.get(url, allow_redirects=True, timeout=5)
    content = response.content.decode("utf-8")
    content = yaml.safe_load(content)
    devices = content["devices"]
    return devices


class _HarpDeviceState:
    """Declarations of ``HarpDevice`` per-instance load state.

    Kept on a plain (non-dataclass) base so they are not taken for dataclass fields.
    """

    _device_module: Any
    _dataset_reader: Any
    _device_schema: Any


_DEVICE_STATE = ("_device_module", "_dataset_reader", "_device_schema")


class HarpDevice(DynamicCollection[HarpRegister], _HarpDeviceState, Generic[TModule]):
    """A Harp device dataset folder: one ``HarpRegister`` child per register of its device module.

    The device module is ``module`` when given; otherwise it is built from the ``device.yml``
    located by ``device_yml_hint``. The device schema (register descriptions, firmware
    version) comes from the module's ``DEVICE_METADATA`` when it has one, else from the
    ``device.yml``; with an explicit ``module`` the schema may be absent.

    Attributes:
        module: The device module, or None to build one from ``device.yml``.
        device_yml_hint: Where to find the ``device.yml``. Defaults to ``device.yml`` in the device folder.
        include_common_registers: Whether to include the core Harp registers.
        keep_type: Whether registers include the ``message_type`` column.
        decode_enums: Whether registers decode group mask values as ``pd.Categorical``.
        demux_bit_masks: Whether registers expand bit masks into one boolean column per flag.

    Examples:
        ```python
        class Behavior(Collection):
            harp_behavior = HarpDevice("Behavior.harp")
            harp_sniff_detector = optional(HarpDevice("SniffDetector.harp"))

        ds = Behavior("session/behavior")
        ds.harp_behavior.analog_data.data      # same as ds.harp_behavior["AnalogData"].data
        ds.harp_behavior.device_schema.whoAmI
        ```
    """

    module: TModule | None = None
    device_yml_hint: DeviceYmlSource = dataclasses.field(default_factory=DeviceYmlByFile)
    include_common_registers: bool = True
    keep_type: bool = True
    decode_enums: bool = True
    demux_bit_masks: bool = False

    _TRANSIENT = (*DynamicCollection._TRANSIENT, *_DEVICE_STATE)

    def _reset_cache(self) -> None:
        """Forget the device module, dataset reader and schema along with the rest of the cache."""
        super()._reset_cache()
        for attr in _DEVICE_STATE:
            object.__setattr__(self, attr, None)

    def _folder(self) -> StreamPath:
        """Return the device dataset folder.

        Returns:
            ``resolved_path`` if it is a directory, else its parent.
        """
        path = self.resolved_path
        return path if path.is_dir() else path.parent

    def _schema(self, module: Any, folder: StreamPath) -> "DeviceModel | None":
        """Find the device schema of an explicit module, or None when there is none.

        Args:
            module: The device module given as ``module``.
            folder: The device dataset folder.

        Returns:
            The schema from ``DEVICE_METADATA``, else from the ``device.yml``, else None.
        """
        metadata = getattr(module, "DEVICE_METADATA", None)
        if metadata is not None:
            try:
                return parse_device_schema(metadata)
            except Exception as exc:  # pylint: disable=broad-except
                logger.debug("Device '%s': DEVICE_METADATA is not a valid schema: %s", self.resolved_name, exc)
        try:
            return parse_device_schema(_resolve_device_yml(self.device_yml_hint, folder))
        except Exception as exc:  # pylint: disable=broad-except
            logger.debug("Device '%s': no device.yml schema available: %s", self.resolved_name, exc)
        return None

    def _read(self) -> list[HarpRegister]:
        """Open the dataset and build one register stream per exposed register.

        Returns:
            The registers, sorted by address.

        Raises:
            FileNotFoundError: If the device folder does not exist, or the ``device.yml`` is
                needed and cannot be found.
            ValueError: If the ``device.yml`` is invalid.
        """
        if not self.resolved_path.exists():
            # Without this check a missing folder would load with every register missing (or,
            # through ``_folder``, read the parent folder).
            raise FileNotFoundError(f"Device folder of '{self.resolved_name}' does not exist: {self.resolved_path}")
        folder = self._folder()
        module: Any = self.module
        if module is None:
            yml = _resolve_device_yml(self.device_yml_hint, folder)
            module = create_device_module(yml, require_converters=False)
            schema: DeviceModel | None = parse_device_schema(yml)
        else:
            schema = self._schema(module, folder)
        with local_file(folder) as local:
            reader = open_dataset(local, module)

        registers: list[HarpRegister] = []
        for address, register_class in sorted(module.REGISTER_MAP.items()):
            name = register_class.__name__
            is_core = core.REGISTER_MAP.get(address) is register_class
            # Private registers (emitted with an underscore-prefixed class name) are never exposed
            if name.startswith("_") or (is_core and not self.include_common_registers):
                continue
            entry = schema.registers.get(name) if schema is not None else None
            description = entry.description if entry is not None and entry.description else register_class.__doc__
            register = HarpRegister(
                register_class=register_class,
                keep_type=self.keep_type,
                decode_enums=self.decode_enums,
                demux_bit_masks=self.demux_bit_masks,
                description=description,
            )
            object.__setattr__(register, "_default_name", name)
            registers.append(register)

        object.__setattr__(self, "_device_module", module)
        object.__setattr__(self, "_dataset_reader", reader)
        object.__setattr__(self, "_device_schema", schema)
        return registers

    @property
    def device_module(self) -> TModule:
        """The device module the registers come from; loads the device implicitly.

        Raises:
            Exception: The device's load error.
        """
        self._solve_data_load()
        return cast(TModule, self._device_module)

    @property
    def dataset_reader(self) -> DatasetReader[TModule]:
        """The ``harp.data.DatasetReader`` over the device folder; loads the device implicitly.

        Raises:
            Exception: The device's load error.
        """
        self._solve_data_load()
        return cast(DatasetReader[TModule], self._dataset_reader)

    @property
    def device_schema(self) -> "DeviceModel":
        """The parsed device schema (``device.yml``); loads the device implicitly.

        Exposes e.g. ``whoAmI``, ``firmwareVersion`` and register descriptions.

        Raises:
            ValueError: If no schema is available (a module without ``DEVICE_METADATA`` and no ``device.yml``).
            Exception: The device's load error.
        """
        self._solve_data_load()
        schema = self._device_schema
        if schema is None:
            raise ValueError(
                f"No device schema available for '{self.resolved_name}': the module has no DEVICE_METADATA "
                "and no device.yml could be read."
            )
        return schema

    def _describe_details(self) -> dict[str, Any]:
        """Device name, WhoAmI and register count, only when loaded.

        Returns:
            ``device_name``, ``who_am_i`` and ``n_registers`` when the device has data, else ``{}``.
        """
        if not self.has_data:
            return {}
        module = self._device_module
        return {
            "device_name": module.DEVICE_NAME,
            "who_am_i": module.WHO_AM_I,
            "n_registers": len(cast(list[DataStream[Any]], self._data)),
        }
