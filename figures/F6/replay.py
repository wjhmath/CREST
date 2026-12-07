import importlib.util
import json
from datetime import datetime
import os
import time
from pathlib import Path
import sys

from matplotlib.figure import Figure

ROOT = historical_data_root / "RARECELL/scRareCell/paper_figures/Figure6_proteomics"
SOURCE = ROOT / "figures/Marfan_Aorta/layout_v14/run_05b58639e713/render_source.py"
LOCK = "32425adea6fd6dbff7e15ef03c2449b0e83b39a41089e5eee65ab61f4b1ecd20"
out = Path(sys.argv[1]).resolve()
if Path(os.environ["CREST_DRAW_RUN"]).resolve() not in out.parents:
    raise ValueError("Output must be inside the current run directory")
out.mkdir()
spec = importlib.util.spec_from_file_location("figure6_historical_v14", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
read_frozen = module.inputs

def verified_frozen_inputs(_output_root):
    d = read_frozen(ROOT)
    if module.sha(d["mf"]) != LOCK:
        raise ValueError(f"Unexpected input manifest {d['mf']}")
    return d

original_save = Figure.savefig

def terminal_save(fig, path, *args, **kwargs):
    if isinstance(path, (str, Path)) and Path(path).suffix.lower() == ".pdf":
        published_date = datetime(2026, 10, 30, 23, 10, 42)
        metadata = dict(kwargs.get("metadata") or {})
        metadata["CreationDate"] = published_date
        kwargs["metadata"] = metadata
    return original_save(fig, path, *args, **kwargs)

# Matplotlib 3.9.4 uses local time.timezone for a naive PDF creation date.
# Set the rendering process timezone to the originally recorded UTC+08 zone.
os.environ["TZ"] = "Asia/Shanghai"
time.tzset()
Figure.savefig = terminal_save
module.inputs = verified_frozen_inputs
sys.argv = [str(SOURCE), "--fig6", str(out), "--dpi", "600"]
module.main()
print(json.dumps({"renderer_sha256": module.sha(SOURCE), "input_manifest_sha256": LOCK}))

