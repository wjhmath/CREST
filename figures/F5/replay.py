"""Rebuild terminal Figure 5 from the historical read-only renderer and frozen sources."""
import os
from pathlib import Path
import runpy
import hashlib
import json
import sys

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

ROOT = historical_data_root / "RARECELL/scRareCell/paper_figures/Figure5_kidney"
RENDERER = ROOT / "drafts/Figure5_SAFE_F_BIG_v7/20261030_202127_49350/render_figure5_f_bigger.py"
GENES = (
    "Hsp90aa1", "Ubb", "Jun", "Hspa1a", "Hspa8", "Hsp90ab1",
    "Top2a", "Diaph3", "Zwilch", "Cdca2", "Plch1", "Cit",
    "Dock10", "Sema5a", "Pdgfd", "Kcnip4", "Bicc1", "D930020B18Rik",
    "Cyp7b1", "Wdr17", "Rnf24", "Slc7a13", "Ghr", "Osbpl8",
)
LABELS = {name.upper(): name for name in GENES}
title_before = "Fibro-inflammatory neighbourhood"
title_after = "Fibro-inflammatory neighborhood"
drawn_markers = set()
original_ticks = Axes.set_yticklabels
original_save = Figure.savefig

def terminal_ticklabels(axes, entries, *args, **kwargs):
    entries = list(entries)
    drawn_markers.update(label for label in entries if isinstance(label, str) and label in LABELS)
    return original_ticks(axes, [LABELS.get(label, label) if isinstance(label, str) else label for label in entries],
                          *args, **kwargs)

def terminal_save(fig, *args, **kwargs):
    if not getattr(fig, "_crest_publication_labels_applied", False):
        changed = 0
        for text in fig.findobj(match=Text):
            original = text.get_text()
            if title_before in original:
                text.set_text(original.replace(title_before, title_after))
                changed += 1
        if changed != 1 or drawn_markers != LABELS.keys():
            raise ValueError(f"Expected one edited title and all markers; missing {LABELS.keys() - drawn_markers}")
        fig._crest_publication_labels_applied = True
    return original_save(fig, *args, **kwargs)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

audit = RENDERER.parent / "audit"
for manifest in ("INPUT_SHA256.json", "READER_SHA256.json"):
    members = json.loads((audit / manifest).read_text())
    for path, sha in members.items():
        if digest(frozen_input_path(path)) != sha:
            raise ValueError(f"Frozen input changed: {path}")
v4 = ROOT / "drafts/Figure5_BEAUTIFIED_v4/20261030_014301_54493"
recorded_v4 = frozen_input_path((v4.parent / "LAST_RUN.txt").read_text().strip())
if recorded_v4.resolve() != frozen_input_path(v4).resolve():
    raise ValueError("Expected the original beautified v4 run")
v3 = frozen_input_path((ROOT / "drafts/Figure5_VECTOR_REBUILD/LAST_RUN.txt").read_text().strip()) / "render_figure5_vector.py"
if digest(v3) != json.loads((v4 / "audit/BASE.json").read_text())["sha256"]:
    raise ValueError("Vector renderer hash does not match the v4 record")
if digest(v4 / "source_data/panel_b_display_coordinates.csv.gz") != "c327e9f5bb678ca33a09a52dab453873baa63a26140008549e87ae697c7a5b3b":
    raise ValueError("Frozen panel B coordinates changed")

out = Path(sys.argv[1]).resolve()
if Path(os.environ["CREST_DRAW_RUN"]).resolve() not in out.parents:
    raise ValueError("Output must be inside the current run directory")
out.mkdir()
for name in ("audit", "figures", "source_data"):
    (out / name).mkdir()

Axes.set_yticklabels = terminal_ticklabels
Figure.savefig = terminal_save
sys.argv = [str(RENDERER), "--root", str(ROOT), "--out", str(out)]
runpy.run_path(str(RENDERER), run_name="__main__")

