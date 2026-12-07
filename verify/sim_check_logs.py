from pathlib import Path
from collections import Counter
import csv,sys,json,hashlib,ast,statistics
root=Path('/home/liyang/BioJiaheWang/RARECELL');out=Path(sys.argv[1])
def tab(p):
    with (out/p).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def dump(name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
s=json.loads((out/'sim_validation.json').read_text());r=json.loads((out/'sim_source_68k.json').read_text())
a,p,b,t=[tab(n) for n in ('sim_60_inputs.tsv','sim_660_detection.tsv','sim_420_partition.tsv','sim_330_type_matches.tsv')]
assert len(a)==60 and len(p)==660 and len(b)==420 and len(t)==330
assert all(v=='0' for v in (row['full_parent_submatrix_unequal_entries'] for row in a))
assert all(not row['v5_fields_beyond_5_1e_6'] and not row['json_fields_beyond_5_1e_6'] for row in p)
assert all(float(q['v5_rule_abs_error'])<1e-10 for q in t)
assert r['compared_entries']==r['raw_mtx_entries']==37323295 and r['value_mismatches']==0 and r['matrix_cells_monotonic'] and r['within_chunk_duplicate_coordinates']==0 and not r['cross_chunk_duplicate_coordinates']
assert r['barcode_order_matches'] and r['gene_symbols_after_make_unique_match'] and r['all_original_label_rows_match']
assert len(s['fingerprints'])>10
gen='notebooks/generate_simulated_data_68k.py'; fgen=next(k for k in s['fingerprints'] if 'USED_FOR' in k)
assert s['fingerprints'][gen]==s['fingerprints'][fgen]
bs=sorted(set(q['method'] for q in b));methods=sorted(set(q['method'] for q in p))
changes=[q for q in t if q["adjusted"]=="True"];assert len(changes)==6 and {q['method'] for q in changes}=={'CellSIUS'}
types=sorted({q['reference_type'] for q in t})
chrows=[]
for z in types:
    q=[v for v in t if v["method"]=="CellSIUS" and v["reference_type"]==z];assert len(q)==10
    chrows.append(dict(reference_type=z,n_repeats=10,v5_mean_F1=statistics.mean(float(v['v5_score']) for v in q),empty_zero_rule_mean_F1=statistics.mean(float(v['empty_zero_rule_score']) for v in q),changes="dataset_006,dataset_007"))
dump('sim_figure2b_corrections.tsv',chrows)
log_rows=[]; alg=[]
for row in p:
    if row["method"]!="CREST":continue
    lp=(root/row['result_csv']).parent/'log.txt'
    with lp.open() as f:line=f.readline().strip()
    node=ast.parse(line,mode='eval').body;assert isinstance(node,ast.Call) and node.func.id=="Namespace"
    params={v.arg:ast.literal_eval(v.value) for v in node.keywords}
    assert params["data_path"]==str(root/'data/simulated2'/row["scenario"]/(row["dataset"]+".h5ad"))
    alg.append({k:v for k,v in params.items() if k not in ("experiment","data_path","save_dir")})
    log_rows.append(dict(scenario=row['scenario'],dataset=row['dataset'],log=str(lp.relative_to(root)),first_line_sha256=hashlib.sha256(line.encode()).hexdigest(),data_path=params['data_path'],historical_save_dir=params['save_dir'],args=json.dumps(alg[-1],sort_keys=True)))
dump("sim_60_core_log_parameters.tsv",log_rows)
same=all(x==alg[0] for x in alg)
s["core_log_parameters"]={"parsed":len(log_rows),"same_60_after_excluding_paths_and_experiment":same,"common":alg[0] if same else None}
s["historical_freeze_generator_equals_current_copy"]=True
s["final_workbook_status_at_run"]="正式工作簿的引用、图2b修订口径和四舍五入均值取自既存交接文档；此批计算独立使用原预测和超算制作表。若同目录有后续正式工作簿核验，以其逐键对照记录为准。"
s["stable_frozen_core_params"]=same
(out/"sim_validation.json").write_text(json.dumps(s,ensure_ascii=False,indent=2)+"\n")
