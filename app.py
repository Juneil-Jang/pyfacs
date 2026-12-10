"""Dev shim for source checkouts: `streamlit run app.py` from the repo root.

The real Streamlit app lives in src/pyfacs/app.py (so it ships inside the
PyPI wheel); this shim just puts src/ on sys.path and executes it.
End users should use the installed `pyfacs` command instead.
"""

import runpy
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))
runpy.run_path(str(_ROOT / "src" / "pyfacs" / "app.py"), run_name="__main__")
