#!/usr/bin/env python3
import csv
import hashlib
import json
import os
import posixpath
import re
import shutil
import tempfile
import zipfile

from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

N = 3475
G = 2421
SIZE = 192722087

XML = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = '{http://schemas.openxmlformats.org/package/2006/relationships}'
RID = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'

def ensure(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def col(address):
    n = 0
    for ch in address:
        if 'A' <= ch <= 'Z':
            n = n * 26 + ord(ch) - 64
        else:
            break
    return n

def sheet_paths(z):
    wb = ET.fromstring(z.read('xl/workbook.xml'))
    rel = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))

    mapping = {
        r.get('Id'): r.get('Target')
        for r in rel.findall(REL + 'Relationship')
    }

    result = {}

    for sh in wb.find(XML + 'sheets'):
        target = mapping[sh.get(RID)]

        if target.startswith('/'):
            path = target.lstrip('/')
        elif target.startswith('xl/'):
            path = target
        else:
            path = posixpath.normpath('xl/' + target)

        result[sh.get('name')] = path

    return result

def rows(z, member, needed):
    with z.open(member) as f:
        for _, row in ET.iterparse(f, events=('end',)):
            if row.tag != XML + 'row':
                continue

            cells = {}

            for c in row.findall(XML + 'c'):
                j = col(c.get('r', ''))
                kind = c.get('t', 'n')
                v = c.findtext(XML + 'v')

                if kind == 's':
                    val = ('shared', int(v))
                    needed.add(int(v))
                elif kind == 'inlineStr':
                    val = ''.join(
                        t.text or ''
                        for t in c.iter(XML + 't')
                    )
                elif kind == 'e':
                    raise RuntimeError('Excel error in input')
                elif v in (None, ''):
                    val = None
                elif kind == 'b':
                    val = v == '1'
                elif kind == 'str':
                    val = v
                else:
                    val = float(v)

                ensure(j not in cells, 'Duplicate Excel cell')
                cells[j] = val

            yield cells
            row.clear()

def strings(z, needed):
    if not needed:
        return {}

    found = {}
    i = 0

    with z.open('xl/sharedStrings.xml') as f:
        it = ET.iterparse(f, events=('start', 'end'))
        _, root = next(it)

        for event, elem in it:
            if event == 'end' and elem.tag == XML + 'si':
                if i in needed:
                    found[i] = ''.join(
                        t.text or ''
                        for t in elem.iter(XML + 't')
                    )

                i += 1
                elem.clear()

                if i % 2048 == 0:
                    root.clear()

                if len(found) == len(needed):
                    break

    ensure(
        len(found) == len(needed),
        'Shared strings could not be resolved'
    )

    return found

def unpack(v, lookup):
    if isinstance(v, tuple) and v[0] == 'shared':
        return lookup[v[1]]
    return v

def file_id(value):
    name = (
        str(value).strip()
        .replace('\\', '/')
        .split('/')[-1]
    )

    match = re.search(
        r'(?<![0-9])([0-9]+)\.d$',
        name,
        flags=re.I
    )

    ensure(
        match is not None,
        'Invalid mass-spec file ID: ' + name
    )

    return match.group(1) + '.d'

def save_csv(path, header, records):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(records)

def main(source, output):
    ensure(
        source.is_file() and source.stat().st_size == SIZE,
        'Excel missing or file size mismatch'
    )

    ensure(
        not output.exists(),
        'Output already exists; refusing overwrite'
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    temp = Path(tempfile.mkdtemp(
        prefix='marfan_stage_',
        dir=output.parent
    ))

    try:
        with zipfile.ZipFile(source) as z:
            sheets = sheet_paths(z)

            for name in ['Table S4', 'Table S12', 'Table S6']:
                ensure(name in sheets, 'Missing ' + name)

            needed = set()
            X = np.full((N, G), np.nan, dtype=np.float32)

            # Table S4: protein quantities and metadata.
            it = rows(z, sheets['Table S4'], needed)
            header = next(it)

            proteins = [
                header.get(j)
                for j in range(6, G + 6)
            ]

            metadata = []

            for i, record in enumerate(it):
                ensure(i < N, 'Too many S4 cells')

                metadata.append([
                    record.get(j)
                    for j in range(1, 6)
                ])

                for j, value in record.items():
                    if j < 6:
                        continue

                    ensure(j <= G + 5, 'Extra protein column')

                    if value is None:
                        continue

                    ensure(
                        isinstance(value, (int, float))
                        and np.isfinite(value)
                        and value >= 0,
                        'Invalid protein intensity'
                    )

                    X[i, j - 6] = value

            ensure(len(metadata) == N, 'Wrong S4 row count')

            # Table S12: hold-out author annotations.
            it = rows(z, sheets['Table S12'], needed)
            header12 = next(it)

            reference = [
                [r.get(j) for j in (1, 2, 3, 20)]
                for r in it
            ]

            ensure(len(reference) == N, 'Wrong S12 row count')

            # Table S6: plate-level cell-type summaries.
            it = rows(z, sheets['Table S6'], needed)
            next(it)

            s6 = [
                [r.get(j) for j in range(1, 10)]
                for r in it
            ]

            lookup = strings(z, needed)

            ensure(
                [
                    unpack(header.get(j), lookup)
                    for j in range(1, 6)
                ] == [
                    'Filename', 'Batch', 'Sex',
                    'Genotype', 'ProtCount'
                ],
                'Unexpected S4 schema'
            )

            ensure(
                [
                    unpack(header12.get(j), lookup)
                    for j in (1, 2, 3)
                ] == [
                    'CellID', 'OriginalLeiden', 'predicted.id'
                ],
                'Unexpected S12 schema'
            )

            proteins = [
                str(unpack(v, lookup)).strip()
                for v in proteins
            ]

            metadata = [
                [unpack(v, lookup) for v in r]
                for r in metadata
            ]

            reference = [
                [unpack(v, lookup) for v in r]
                for r in reference
            ]

            s6 = [
                [unpack(v, lookup) for v in r]
                for r in s6
            ]

        ensure(all(proteins), 'Empty protein names')

        ids4 = [file_id(r[0]) for r in metadata]
        ids12 = [file_id(r[0]) for r in reference]

        ensure(
            len(set(ids4)) == N
            and len(set(ids12)) == N,
            'Duplicate mass-spec run IDs'
        )

        right = dict(zip(ids12, reference))

        missing = sorted(set(ids4) - set(ids12))
        extra = sorted(set(ids12) - set(ids4))

        if missing or extra:
            error_file = output.parent / 'MARFAN_UNMATCHED_IDS.csv'

            save_csv(
                error_file,
                ['problem', 'cell_id'],
                [('S4_not_S12', x) for x in missing]
                + [('S12_not_S4', x) for x in extra]
            )

            raise RuntimeError(
                'Incomplete cell ID alignment: ' + str(error_file)
            )

        save_csv(
            temp / 'CELL_METADATA_HOLDOUT.csv',
            [
                'cell_id', 'batch', 'sex', 'genotype',
                'author_prot_count', 'S12_full_path',
                'S12_OriginalLeiden', 'S12_predicted_id',
                'S12_prediction_score_max'
            ],
            [
                [
                    key, r[1], r[2], r[3], r[4],
                    right[key][0], right[key][1],
                    right[key][2], right[key][3]
                ]
                for key, r in zip(ids4, metadata)
            ]
        )

        observed = np.isfinite(X) & (X > 0)
        protein_counts = observed.sum(axis=0)

        save_csv(
            temp / 'PROTEIN_FEATURES.csv',
            ['protein', 'n_detected_cells', 'fraction_detected'],
            [
                [name, int(n), float(n / N)]
                for name, n in zip(proteins, protein_counts)
            ]
        )

        save_csv(
            temp / 'AUTHOR_S6_CELLTYPE_BY_BATCH.csv',
            [
                'FullAnnot', 'Plate', 'Sex', 'Geno',
                'CellType', 'Count', 'ObsCells',
                'CellType_SexGeno', 'PercentCellType'
            ],
            s6
        )

        np.save(
            temp / 'RAW_PROTEIN_INTENSITY.npy',
            X,
            allow_pickle=False
        )

        per_cell = observed.sum(axis=1)

        author_counts = np.asarray(
            [float(r[4]) for r in metadata]
        )

        audit = {
            'status': 'EXTRACTED_NOT_TRAINED',
            'n_cells': N,
            'n_proteins': G,
            'S4_S12_trailing_run_id_matches': N,
            'protein_names_duplicated': G - len(set(proteins)),
            'observed_fraction': float(observed.mean()),
            'median_positive_proteins_per_cell':
                float(np.median(per_cell)),
            'median_author_protcount':
                float(np.median(author_counts)),
            'median_author_minus_matrix_count':
                float(np.median(author_counts - per_cell)),
            'author_count_exact_match_fraction':
                float(np.mean(author_counts == per_cell)),
            'sex': dict(Counter(str(r[2]) for r in metadata)),
            'genotype': dict(Counter(str(r[3]) for r in metadata)),
            'batches': dict(sorted(
                Counter(str(r[1]) for r in metadata).items()
            )),
            'S12_OriginalLeiden_counts': dict(sorted(
                Counter(str(right[k][1]) for k in ids4).items()
            )),
            'S12_predicted_id_counts': dict(sorted(
                Counter(str(right[k][2]) for k in ids4).items()
            )),
            'S6_summary_rows': len(s6),
            'animal_ID_verified': False,
            'note': (
                'Author Leiden and label-transfer annotations '
                'are held out. Batch does not automatically '
                'equal biological animal ID.'
            ),
            'source_sha256': sha(source)
        }

        (temp / 'EXTRACTION_AUDIT.json').write_text(
            json.dumps(audit, indent=2, ensure_ascii=False)
        )

        (temp / 'SHA256SUMS.txt').write_text(
            ''.join(
                sha(p) + '  ' + p.name + '\n'
                for p in sorted(temp.iterdir())
                if p.is_file()
            )
        )

        temp.rename(output)

        print('========== MARFAN VERIFIED EXTRACTION ==========')
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        print('[OUTPUT]', output)

    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise

root = Path(os.environ['MARFAN_FIG6_ROOT'])

main(
    root / 'sources/Marfan_Aorta_MSV000097486'
    / 'Marfan_Saddic2026_mmc1.xlsx',
    root / 'analysis/Marfan_Aorta/extract_v4'
)
