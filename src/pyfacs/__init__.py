"""PyFACS: minimal-dependency FACS analysis (Streamlit + FlowKit + scanpy + harmonypy)."""

from importlib import metadata

try:
    __version__ = metadata.version("pyfacs")
except metadata.PackageNotFoundError:  # source checkout, not installed
    __version__ = "0.1.0"
