# ======================================================================
# src/__init__.py  (ditulis oleh Sel 2)
# Menggabungkan semua modul di folder src/ supaya bisa dipakai dengan:  import src as hc
# ======================================================================
import importlib
import os

_here = os.path.dirname(os.path.abspath(__file__))
for _name in ("data", "nn", "ga", "pso", "fuzzy", "pipeline"):
    if os.path.exists(os.path.join(_here, _name + ".py")):
        _mod = importlib.import_module("." + _name, __name__)
        globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})
