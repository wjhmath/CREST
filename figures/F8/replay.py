"""Rebuild all Figure 8 panels from verified frozen v18/v19/v20/v21 data."""
import argparse
import hashlib
import json
import tempfile
import os
from pathlib import Path

run_root = Path(os.environ["CREST_DRAW_RUN"]).resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, help='an uncreated output directory under the current run directory')
args = parser.parse_args()
if args.out is None:
    output = Path(tempfile.mkdtemp(prefix='F8_redraw_', dir=run_root))
else:
    output = args.out.resolve()
    if run_root not in output.parents:
        parser.error('--out must be under the current run directory')
    output.mkdir()

project = historical_data_root / "RARECELL"
figure = project / 'scRareCell/paper_figures/Figure8_clonal_fate'
source = figure / 'scripts/figure8_v22_dense.py'
expected = 'daae8166e4466d4d98bb2f2a139668bea84d0c832b69ea0309393e97f5d1d56c'
original = source.read_bytes()
assert hashlib.sha256(original).hexdigest() == expected
scope = {'__file__':str(source), '__name__':'figure8_read_only_replay'}
for old,new in {
    b"'Programmes'":b"'Programs'",
    b"'Clone programmes'":b"'Clone programs'",
    b"'Endpoint programmes'":b"'Endpoint programs'",
    b"(76.5,'Programme z')":b"(78.28047,'Program z')",
}.items():
    assert original.count(old) == 1
    original=original.replace(old,new)
exec(compile(original, str(source), 'exec'), scope)
work = figure / 'GSE279162_v1'
history = work/'analysis/figure8_dense_v22/run_20261021_213824_104341'
# Independently pin each historical input path to the v22 frozen manifest.
manifest = json.loads((history/'INPUT_SHA256.json').read_text())
for name,sha in manifest.items():
    assert scope['sha'](frozen_input_path(name)) == sha, name
data = scope['load'](work)
assert {frozen_input_path(name): sha for name, sha in data['hashes'].items()} == {
    frozen_input_path(name): sha for name, sha in manifest.items()
}
out = Path(tempfile.mkdtemp(prefix='render_', dir=output))
scope['export'](data,out)
scope['draw'](data,out,600)
pdf = out/'Figure8_v22_DENSE.pdf'
pdf.rename(output/'F8.pdf')
print(output/'F8.pdf')
