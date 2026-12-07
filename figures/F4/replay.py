"""Rebuild the GSE84133 terminal plot with its published editorial labels."""
import importlib.util
import os
from pathlib import Path
import sys

from matplotlib.figure import Figure
from matplotlib.text import Text

ROOT = historical_data_root / "RARECELL/scRareCell/paper_figures/Figure4_pancreas"
DRAW = ROOT / "scripts/story_compact_v84_clean/render_20261006_002525_76459.py"
BASE_DRAW = ROOT / "scripts/story_redesign_v5/redraw_20261005_225012_76459.py"
BASE = ROOT / "runs/reference_style_v3/20261005_212641_76459"
ANALYSIS = ROOT / "runs/story_extension_v4/20261005_221258_76459"
module_spec = importlib.util.spec_from_file_location("figure4_historical_v84", DRAW)
module = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(module)
original_short_name = module.short_pathway
pathway_names = {"OXPHOS [G]": "OXPHOS (GO)", "OXPHOS [H]": "OXPHOS (Hallmark)"}

def terminal_short_name(value):
    return pathway_names.get(str(value), original_short_name(value))

original_save = Figure.savefig
def terminal_save(fig, path, *args, **kwargs):
    full_figure = isinstance(path, (str, Path)) and Path(path).name.startswith("Figure4_Pancreas_AH_v5.")
    if full_figure and not getattr(fig, "_crest_publication_labels_applied", False):
        text = fig.findobj(match=Text)
        titles = [artist for artist in text if artist.get_text() == "scRareCell"]
        entries = [artist for artist in text if artist.get_text() == "Other cells"]
        if len(titles) != 1 or len(entries) != 2:
            raise ValueError("Historical Panel C reference labels are unavailable")
        titles[0].set_text("CREST")
        rightmost = max(entries, key=lambda item: item.axes.get_position().x0)
        rightmost.set_text("Unselected cells")
        fig._crest_publication_labels_applied = True
    return original_save(fig, path, *args, **kwargs)

out = Path(sys.argv[1]).resolve()
if Path(os.environ["CREST_DRAW_RUN"]).resolve() not in out.parents:
    raise ValueError("Output must be inside the current run directory")
if out.exists():
    raise FileExistsError(out)
module.short_pathway = terminal_short_name
Figure.savefig = terminal_save
sys.argv = [
    str(DRAW), "--v5-script", str(BASE_DRAW), "--base", str(BASE),
    "--analysis", str(ANALYSIS), "--out", str(out), "--dpi", "600",
]
module.main()

