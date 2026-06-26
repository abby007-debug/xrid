# reference_db_loader.py
# Drop this next to tools.py and add ONE import at the top of tools.py:
#
#   from reference_db_loader import load_reference_db
#   REFERENCE_DATABASE = load_reference_db()
#
# That's the only change needed in tools.py.

import json
import os

_DB_PATH = os.path.join(os.path.dirname(__file__), "reference_db.json")

def load_reference_db(path: str = _DB_PATH) -> dict:
    """
    Load reference_db.json built by build_reference_db.py.
    Falls back to the hardcoded REFERENCE_DATABASE in tools.py if file not found.
    """
    if not os.path.exists(path):
        print(f"[WARNING] reference_db.json not found at {path}.")
        print("[WARNING] Run build_reference_db.py first. Using hardcoded 13-phase DB.")
        return None  # tools.py will keep its own dict

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    phases = data.get("phases", {})

    # Convert to the format tools.py expects:
    # { "phase name": { "peaks": [...], "intensity": [...], "reference": "JCPDS ..." } }
    converted = {}
    for name, info in phases.items():
        converted[name] = {
            "peaks":     info["peaks"],
            "intensity": info["intensity"],
            "reference": info.get("jcpds", "COD"),
        }

    n = len(converted)
    print(f"[DB] Loaded {n} reference phases from {os.path.basename(path)}")
    return converted