import collections,csv,gzip,hashlib,json,math,sys,datetime,re
from pathlib import Path
import h5py,numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
from collections import Counter,defaultdict
root=Path("/home/liyang/BioJiaheWang/RARECELL");prior=root.parent/"CREST_repository_audit/step01_20261207";out=Path(sys.argv[1])
d=Path("scRareCell/paper_figures/Figure2_simulation"); fr=d/"frozen/20260529_simulated2_68k_v7_MAIN6_final"; tables=d/"final/Figure2_COMPLETE_FINAL_v5_CREST_11methods/tables"
def rd(p,sep=","):
    with (p if p.is_absolute() else root/p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f,delimiter=sep))
def sha(p):
    with (p if p.is_absolute() else root/p).open("rb") as h:
        dig=hashlib.sha256()
        for b in iter(lambda:h.read(1048576),b""):dig.update(b)
        return dig.hexdigest()
def write(name,rows):
    with (out/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n");w.writeheader();w.writerows(rows)
def flag(s):
    if s in ("1","true","True","TRUE","1.0"):return 1
    if s in ("0","false","False","FALSE","0.0"):return 0
    raise ValueError(s)
def text(n):
    if isinstance(n,h5py.Group):
        cats=n['categories'].asstr()[:]
        return cats[n["codes"][:]]
    return n.asstr()[:] if n.dtype.kind in ('S','O','U') else n[:]
def mat(x):
    cls={"csr_matrix":sparse.csr_matrix,"csc_matrix":sparse.csc_matrix}[x.attrs["encoding-type"]]
    return cls((x["data"][:],x["indices"][:],x["indptr"][:]),shape=tuple(x.attrs["shape"]))
def keyed(rows,k):return {r[k]:r for r in rows}
def div(a,b):return a/b if b else 0.
def measures(y,p):
    tp,fp,fn,tn=(int(np.count_nonzero(q)) for q in (y&p,~y&p,y&~p,~y&~p))
    n=tp+fp+fn+tn;pr=div(tp,tp+fp);rec=div(tp,tp+fn)
    exp=((tp+fn)*(tp+fp)+(tn+fp)*(tn+fn))/(n*n)
    vals={"F1":div(2*tp,2*tp+fp+fn),"Precision":pr,"Recall":rec,"MCC":div(tp*tn-fp*fn,math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),"G_mean":math.sqrt(rec*div(tn,tn+fp)),"Kappa":div((tp+tn)/n-exp,1-exp)}
    return (tp,fp,fn,tn),vals
def sign(y,p): return div(2*np.count_nonzero(y&p),int(y.sum())+int(p.sum()))
book=[r for r in rd(prior/'benchmarks_runs.tsv','\t') if r['experiment']=='MAIN6']
groups=defaultdict(list)
for r in book:groups[r['scenario'],r['dataset']].append(r)
v5_file=tables/"simulated2_68k_v7_MAIN6_detection_metrics_11methods_CREST.csv"
v5={(r['scenario'],r['dataset'],r['method']):r for r in rd(v5_file)}
bp_file=tables/"BPMS_MAIN6_long_CREST.csv"
bp={(r['scenario'],r['dataset'],r['method']):r for r in rd(bp_file)}
typ_file=tables/"per_rare_type_F1_long_11methods_CREST.csv"
per={(r['scenario'],r['dataset'],r['method'],r['rare_type']):r for r in rd(typ_file)}
tasks={}
for suf in ("all","noCIARA"):
    p=d/"tables"/f"simulated2_68k_v7_{suf}_tasks.tsv"
    with (root/p).open() as f: tasks[suf]={(r[1],r[2],r[0]):r for r in csv.reader(f,delimiter='\t') if len(r)==7}
source=Path("data/chuli/68kPBMC.h5ad")
with h5py.File(root/source) as h:
    orig_ids=text(h['obs/_index']); oi={s:i for i,s in enumerate(orig_ids)}; orig_labels=text(h['obs/cell_type'])
    orig_genes=text(h['var/_index']); gi={s:i for i,s in enumerate(orig_genes)}
    X=mat(h['X'])
assert len(oi)==len(orig_ids) and len(gi)==len(orig_genes)
mu=np.asarray(X.mean(axis=0)).ravel()
msq=np.asarray(X.power(2).mean(axis=0)).ravel()
top=np.argsort(msq-mu**2)[::-1][:3000]
reduced=X[:,top].tocsr()
del X
ref_genes=list(orig_genes[top])
sim_rows=[]; pred_rows=[]; type_rows=[]; bp_rows=[]; corrections=[]; runtime_code_fields=Counter(); nonempty_logs=Counter()
print("reference ready",len(orig_ids),len(orig_genes),flush=True)
for (sce,ds),runs in sorted(groups.items()):
    r0=runs[0]; hp=Path(r0['h5ad']); lp=Path(r0['label_csv']); lab=rd(lp)
    ids=[r['cell_id'] for r in lab];alt=[r['cell_id_alt'] for r in lab];ty=np.array([r['true_label'] for r in lab]);y=np.array([bool(flag(r['is_rare'])) for r in lab])
    assert len(ids)==len(set(ids))==len(set(alt))==len(lab)
    with h5py.File(root/hp) as h:
        hids=text(h['obs/_index']);h_alt=text(h['obs/cell_id_alt']);h_types=text(h['obs/true_label']);h_rare=text(h['obs/is_rare']);hgenes=list(text(h['var/_index']))
        meta=h['uns/simulation_meta']; saved_seed=int(meta['seed'][()]);saved_sce=meta['scenario'][()].decode()
        rare_types=sorted(text(h['uns/rare_types'])); row_idx=np.array([oi[a] for a in alt])
        genes_eq=hgenes==ref_genes
        if genes_eq:
            diff=reduced[row_idx,:]-mat(h['X']).tocsr();diff.eliminate_zeros();n_expr=int(diff.nnz)
        else:n_expr=-1
        aligned=bool(np.array_equal(hids,ids) and np.array_equal(h_alt,alt) and np.array_equal(h_types,ty) and np.array_equal(h_rare,y))
        parent_label=bool(np.array_equal(orig_labels[row_idx],ty))
        rare_ok=np.array_equal(np.isin(ty,rare_types),y)
    sim_rows.append(dict(scenario=sce,dataset=ds,h5ad=str(hp),labels=str(lp),h5ad_sha256=sha(hp),labels_sha256=sha(lp),cells=len(ids),genes=len(hgenes),seed=saved_seed,seed42_plus_rep_matches=saved_seed==42+int(ds[-3:]),scenario_identity=saved_sce==sce,source_cell_ids_unique=True,source_cell_annotation_matches=parent_label,frozen_H5AD_vs_label_ID_and_annotation=aligned,gene_names_and_variance_order_match=genes_eq,full_parent_submatrix_unequal_entries=n_expr,rare_flag_vs_stored_types=bool(rare_ok)))
    for r in runs:
        m=r["method"]; paper="CREST" if m=="scRareCell" else m; key=(sce,ds,paper)
        res=Path(r['result_csv']); data=rd(res); mp=keyed(data,"cell_id"); ss=set(mp)
        if len(mp)!=len(data) or len(mp)!=len(lab):raise ValueError(('count',m,ds,len(data),len(mp)))
        if ss==set(ids): lk="cell_id"; ordered=[mp[v] for v in ids]
        elif ss==set(alt): lk="cell_id_alt"; ordered=[mp[v] for v in alt]
        else:raise ValueError(("unmatched",sce,ds,m))
        p=np.array([bool(flag(q['is_rare_pred'])) for q in ordered]); c,metric=measures(y,p)
        j=json.loads((root/r['metric_source']).read_text());v=v5[key]
        err={k:abs(metric[k]-float(j[k])) for k in metric};ev={k:abs(metric[k]-float(v[k])) for k in metric}
        runtime=root/res.parent/"runtime_log.json"
        if runtime.exists():
            rt=json.loads(runtime.read_text()); sig=[k for k in rt if 'sha' in k.lower() or 'commit' in k.lower() or 'version' in k.lower()];runtime_code_fields.update(sig)
        else:sig=[]
        for lf in ("log.txt","ciara_stdout.log","run.log"):
            if (root/res.parent/lf).is_file():nonempty_logs[m,lf]+=1
        task_matches=[]
        for k in tasks:
            rec=tasks[k].get((sce,ds,m))
            if rec and Path(rec[3])==root/hp and Path(rec[4])==root/lp and Path(rec[6])==root/res.parent:task_matches.append(k)
        pred_rows.append(dict(scenario=sce,dataset=ds,method=paper,cell_id_mapping="cell_id -> "+lk,matched_ids=len(mp),result_csv=str(res),source_sha256=sha(res),TP=c[0],FP=c[1],FN=c[2],TN=c[3],**metric,max_error_vs_run_json=max(err.values()),max_error_vs_v5=max(ev.values()),json_fields_beyond_5_1e_6=",".join(k for k in err if err[k]>5.1e-6),v5_fields_beyond_5_1e_6=",".join(k for k in ev if ev[k]>5.1e-6),task_lists_matching_source_paths=",".join(task_matches),runtime_identity_field_names=",".join(sig)))
        if key in bp:
            b=bp[key]; cluster=b['cluster_col']; z=np.array([q[cluster] for q in ordered]); tvals,tidx=np.unique(ty,return_inverse=True);zvals,zidx=np.unique(z,return_inverse=True); nt,nz=len(tvals),len(zvals); M=np.bincount(tidx*nz+zidx,minlength=nt*nz).reshape(nt,nz)
            D=2*M/(M.sum(0)[None,:]+M.sum(1)[:,None]); ix,iy=linear_sum_assignment(-D); score=D[ix,iy].sum()/max(nt,nz);nmi=normalized_mutual_info_score(ty,z);ari=adjusted_rand_score(ty,z)
            bp_rows.append(dict(scenario=sce,dataset=ds,method=paper,cluster_col=cluster,n_classes=nt,n_clusters=nz,BPMS=score,NMI=nmi,ARI=ari,max_error_vs_v5=max(abs(float(b[k])-q) for k,q in [("BPMS",score),("NMI",nmi),("ARI",ari)])))
        if sce=='Sim2-PBMC-3':
            bcol=next((k for k in ["predicted_cluster","predicted_label"] if k in ordered[0]),None)
            predcluster=np.array([q[bcol] for q in ordered]) if bcol else np.where(p,'rare_pred','abundant_pred')
            for rt in rare_types:
                rec=per[key+(rt,)]; mask=ty==rt; glob=sign(mask,p)
                score=max([glob]+[sign(mask,p&(predcluster==c)) for c in np.unique(predcluster[p])])
                fallback=max([score]+[sign(mask,predcluster==c) for c in np.unique(predcluster)]) if not p.any() else score
                if rec["match_mode"]=="binary_rare":fallback=glob
                base=float(rec['F1']);change=abs(score-base)>1e-10
                type_rows.append(dict(scenario=sce,dataset=ds,method=paper,reference_type=rt,cluster_col=bcol or "binary partition",predicted_rare_cells=int(p.sum()),true_type_cells=int(mask.sum()),v5_score=base,v5_recomputed=fallback,empty_zero_rule_score=score,v5_rule_abs_error=abs(fallback-base),adjusted=change))
                if change:corrections.append(type_rows[-1])
    if len(sim_rows)%10==0:print("datasets checked",len(sim_rows),flush=True)
write("sim_60_inputs.tsv",sim_rows);write("sim_660_detection.tsv",pred_rows);write("sim_420_partition.tsv",bp_rows);write("sim_330_type_matches.tsv",type_rows)
digests={}
for p in [source,Path('notebooks/generate_simulated_data_68k.py'),*sorted((root/fr/"scripts").glob("*.py")), *sorted((root/fr/"scripts").glob("*.sh")),d/"scripts/test_bpms_simulation_main6.py",d/"scripts/plot_figure2_final_v5_CREST_11methods.py",d/"tables/simulated2_68k_v7_all_tasks.tsv",d/"tables/simulated2_68k_v7_noCIARA_tasks.tsv",bp_file,typ_file,v5_file]:
    if p.is_absolute():p=p.relative_to(root)
    digests[str(p)]=sha(p)
res={"source":str(source),"source_cells":len(oi),"source_genes":len(gi),"datasets":len(sim_rows),"matrix_identical":sum(r['full_parent_submatrix_unequal_entries']==0 for r in sim_rows),"var_order_equal":sum(r["gene_names_and_variance_order_match"] for r in sim_rows),"source_type_equal":sum(r["source_cell_annotation_matches"] for r in sim_rows),"h5ad_labels_equal":sum(r["frozen_H5AD_vs_label_ID_and_annotation"] for r in sim_rows),"meta_ok":sum(r['seed42_plus_rep_matches'] and r['scenario_identity'] and r['rare_flag_vs_stored_types'] for r in sim_rows),"predictions":len(pred_rows),"detection_v5_equal":sum(not q["v5_fields_beyond_5_1e_6"] for q in pred_rows),"detection_json_equal":sum(not q["json_fields_beyond_5_1e_6"] for q in pred_rows),"detection_max_error_v5":max(q['max_error_vs_v5'] for q in pred_rows),"partition":len(bp_rows),"partition_max_error":max(x['max_error_vs_v5'] for x in bp_rows),"type_rows":len(type_rows),"type_v5_max_error":max(x['v5_rule_abs_error'] for x in type_rows),"changed_rows":len(corrections),"changed_groups":sorted(set((r["method"],r["dataset"]) for r in corrections)),"runtime_identity_fields":dict(runtime_code_fields),"execution_logs":{','.join(k):v for k,v in nonempty_logs.items()},"task_lists_evidence":dict(Counter(r["task_lists_matching_source_paths"] for r in pred_rows)),"fingerprints":digests}
(out/"sim_validation.json").write_text(json.dumps(res,indent=2,ensure_ascii=False)+"\n")
print(json.dumps({k:v for k,v in res.items() if k!="fingerprints"},ensure_ascii=False))
