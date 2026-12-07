"""The package version, from the installed metadata (pyproject.toml)."""
from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("optkey")
except PackageNotFoundError:  # source tree without an install
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
