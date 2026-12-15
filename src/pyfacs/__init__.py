"""PyFACS: local cytometry analysis with event, donor and batch QC."""

from importlib import metadata

try:
    __version__ = metadata.version("pyfacs")
except metadata.PackageNotFoundError:  # source checkout, not installed
    __version__ = "0.3.1"
