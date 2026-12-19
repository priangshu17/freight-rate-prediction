"""Formal development screen. Reuse previous scripts without editing the archived experiments."""
from pathlib import Path
import sys
import os

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"eda"/"diagnostics"))
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".mplconfig"))
OUT=ROOT/"outputs"/"modelling"
OUT.mkdir(parents=True,exist_ok=True)
