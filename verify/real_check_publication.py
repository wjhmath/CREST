import sys,csv,json,math,hashlib,os
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,pandas as pd,openpyxl
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score,adjusted_mutual_info_score,normalized_mutual_info_score
from openpyxl.utils import get_column_letter
out=Path(sys.argv[1]);root=Path('/home/liyang/BioJiaheWang/RARECELL')
books=out/'supplied_manuscript/data'
source=openpyxl.load_workbook(books/'CREST_Source_Data.xlsx',read_only=True,data_only=True)
supp=openpyxl.load_workbook(books/'CREST_Supplementary_Data.xlsx',read_only=True,data_only=True)
def df(p,sep=','):return pd.read_csv(p,sep=sep,dtype=str,keep_default_na=False,low_memory=False)
def he(p):
    with p.open('rb') as f:return hashlib.sha256(f.read()).hexdigest()
def table(r,h,start=0):
    return {k:r[i] for i,k in enumerate(h) if k and i>=start}
def sheets(w,sn):
    x=list(w[sn].values);return x,[table(r,x[4]) for r in x[5:]]
stats={}; bad=[]; eps=1e-9
def cmp(group,key,a,b,tol=eps):
    st=stats.setdefault(group,{'comparisons':0,'matched':0,'max_absolute_difference':0,'mismatch_count':0})
    st['comparisons']+=1
    def null(x):return x is None or str(x).strip().lower() in ('','na','nan','n/a')
    if null(a) or null(b):ok=null(a) and null(b)
    else:
        try:
            d=abs(float(a)-float(b));st['max_absolute_difference']=max(st['max_absolute_difference'],d);ok=d<=tol
        except (TypeError,ValueError):ok=str(a)==str(b)
    if ok:st['matched']+=1
    else:
        st['mismatch_count']+=1
        if st['mismatch_count']<=6:bad.append([group,str(key),str(a),str(b)])
def flag(x):return x.astype(str).str.lower().map({'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0}).to_numpy()
def red(x):return 'CREST' if x=='scRareCell' else x
def orig(x):return 'scRareCell' if x=='CREST' else x
bench= df(root.parent/'CREST_repository_audit/step01_20261207/benchmarks_runs.tsv','\t');bench=bench.loc[bench.experiment.eq('FINAL20')]
method_order=list(dict.fromkeys(map(red,bench.method)))
dat= df(out/'real_datasets.tsv','\t').set_index('dataset')
raw_check=df(out/'real_prediction_checks.tsv','\t'); lab={};call={}; cellstat={}; pertype={}; retiname='GSE63473_Retina'
_,r_s4=sheets(supp,'Table S4 real datasets')
s4pub={r['dataset']:r for r in r_s4}
for ds,d in dat.iterrows():
    z=df(root/d.benchmark_labels);c=df(root/d.calls)
    lab[ds]=z;call[ds]=c
    known=flag(c.annotated)==1;rare=flag(c.is_rare)==1
    vals=z['true_label'].str.strip();counts=vals[known&rare].value_counts()
    m={'n_cells':len(z),'n_features':int(d.n_features),'n_reference_groups_all':vals.nunique(),'n_annotated_groups':vals[known].nunique(),'n_rare_annotated_groups':len(counts),'n_rare_annotated_cells':sum(counts),'n_unassigned_cells':int((~known).sum()),'min_rare_group_cells':min(counts)}
    cellstat[ds]=m
    for k,value in m.items():cmp('S4 dataset sizes and annotations',ds+'/'+k,s4pub[ds][k],value)
    present={meth:c[meth].str.strip().ne('').any() for meth in map(orig,method_order)}
    for typ,n in counts.items():
        idx=(vals==typ).to_numpy()
        pertype[ds,typ]=(n,len(z),{red(meth):float(np.sum(flag(c.loc[idx,meth]))/n) if present[meth] else None for meth in map(orig,method_order)})
_,r5=sheets(supp,'Table S5 real runs')
met={};dtmetrics=['F1','Precision','Recall','MCC','Kappa','G_mean'];frozen={ (r['dataset'],r['method']):r for r in r5}
for r in raw_check.to_dict('records'):
    ds,m=r['dataset'],red(r['method']);ps=frozen[ds,m]
    known=flag(call[ds].annotated)==1; valid=r['F1']!=''
    for k, val in [('n_total',len(known)),('n_annotated',int(known.sum())),('n_unknown',int((~known).sum()))]:cmp('S5 coverage',f'{ds}/{m}/{k}',ps[k],val)
    cmp('S5 availability',ds+'/'+m,ps['availability']=='Available',valid)
    if valid:
        tp,fp,fn,tn=(int(float(r[k])) for k in ['TP','FP','FN','TN'])
        rat=lambda a,b:a/b if b else 0
        n=tp+fp+fn+tn; pe=((tp+fn)*(tp+fp)+(fp+tn)*(fn+tn))/n**2
        vals={'known_TP':tp,'known_FP':fp,'known_FN':fn,'known_TN':tn,'n_unknown_called':int(sum(flag(call[ds].loc[~known,orig(m)]))),'F1':rat(2*tp,2*tp+fp+fn),'Precision':rat(tp,tp+fp),'Recall':rat(tp,tp+fn),'MCC':rat(tp*tn-fp*fn,math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),'Kappa':rat((tp+tn)/n-pe,1-pe),'G_mean':math.sqrt(rat(tp,tp+fn)*rat(tn,tn+fp)),'FPR':rat(fp,fp+tn)}
    else:vals={k:None for k in ['known_TP','known_FP','known_FN','known_TN','n_unknown_called',*dtmetrics,'FPR']}
    met[ds,m]=vals
    for k,value in vals.items():cmp('S5 original predictions vs run table',f'{ds}/{m}/{k}',ps[k],value)
common={d for d in dat.index if all(met[d,m]['F1'] is not None for m in method_order)}
for r in r5:cmp('S5 common membership',r['dataset']+'/'+r['method'],r['shared_by_all_methods'],r['dataset'] in common)
def available(m,k,ds):return [met[d,m][k] for d in ds if met[d,m][k] is not None]
for tab,scope in [('Table S5 common means',common),('Table S5 available means',dat.index)]:
    _,rr=sheets(supp,tab)
    for r in rr:
        m=r['method']
        for k in dtmetrics+(['FPR'] if tab=='Table S5 common means' else []):
            v=available(m,k,scope);cmp(tab,f'{m}/{k}',r[k],np.mean(v))
        cmp(tab,m+'/n',r['n_datasets'],len(v))
_,rr=sheets(supp,'Table S5 F1 matrix')
for r in rr:
    for m in method_order:cmp('S5 F1 matrix',r['dataset']+'/'+m,r[m],met[r['dataset'],m]['F1'])
_,r6=sheets(supp,'Table S6 partitions')
partition_cols={r['method']:r['cluster_col'] for r in r6}; pmethods=list(partition_cols)
partition_rows={(r['dataset'],r['method']):r for r in r6}
bp_file=next((root/'scRareCell/paper_figures/Figure3_real/tables').glob('Figure3_BPMS_test_20260924_182852/BPMS_COMMON10_long.csv'))
bp_old={(r['dataset'],red(r['method'])):r for r in df(bp_file).to_dict('records')}
for key,r in partition_rows.items():
    for k,v in r.items():
        if k not in ('dataset','method'):cmp('S6 all stored partition fields vs historical table',str(key)+k,v,bp_old[key][k])
    cmp('S6 rows and file keys',str(key),True,key in bp_old)
parts={};nmis={}; retina_pred={}
method_lookup={(r['dataset'],red(r['method'])):r for r in raw_check.to_dict('records')}
for r in bench.to_dict('records'):
    d,m=r['dataset'],red(r['method']);rc=method_lookup[d,m]
    if not rc['F1'] or (m not in pmethods and d!=retiname):continue
    pkey,tkey=rc['historical_mapping'].split(' -> '); pred=df(root/r['result_csv']).set_index(pkey,drop=False)
    z=lab[d];p=pred.loc[z[tkey]].reset_index(drop=True); truth=z.true_label.str.strip(); 
    if d==retiname:retina_pred[m]=p
    if m not in pmethods:continue
    col=partition_rows.get((d,m),{}).get('cluster_col',partition_cols[m])
    if col not in p:continue
    y=p[col].astype(str)
    if y.str.strip().eq('').any():continue
    nmis[d,m]=normalized_mutual_info_score(truth,y,average_method='arithmetic')
    if (d,m) not in partition_rows:continue
    ct=pd.crosstab(truth.to_numpy(),y.to_numpy()).to_numpy(dtype=float); nr,nc=ct.shape
    dice=2*ct/(ct.sum(1)[:,None]+ct.sum(0)[None,:]);i,j=linear_sum_assignment(-dice);dsum=float(dice[i,j].sum())
    vals={'n_cells':len(y),'n_true_classes':nr,'n_pred_clusters':nc,'cluster_abs_diff':abs(nr-nc),'BPMS':dsum/max(nr,nc),'NMI':nmis[d,m],'AMI':adjusted_mutual_info_score(truth,y),'ARI':adjusted_rand_score(truth,y),'Matched_Dice_Mean':dsum/len(i),'Matched_Dice_Sum':dsum,'Cardinality_Factor':min(nr,nc)/max(nr,nc),'pred_true_cluster_ratio':nc/nr}
    parts[d,m]=vals
    for k,val in vals.items():cmp('S6 independently recomputed from full-cell saved partitions',f'{d}/{m}/{k}',partition_rows[d,m][k],val)
_,rr=sheets(supp,'Table S6 means')
for r in rr:
    m=r['method'];sub=[v for (d,name),v in parts.items() if name==m];cmp('S6 means from full-cell partitions',m+'/n',r['n_datasets'],len(sub))
    for k in r.keys()-{'method','n_datasets'}:cmp('S6 means from full-cell partitions',m+'/'+k,r[k],np.mean([v[k] for v in sub]))
# Underlying values, means, quantiles and paired common FPR.
for suffix,k in [('a','F1'),('b','MCC'),('c','Kappa'),('d','G_mean'),('e','FPR_difference'),('f','BPMS'),('g','absolute_cluster_count_error')]:
    sn='Supp. Fig. 1'+suffix
    rows=list(source[sn].values); hdr=rows[4]; groups=defaultdict(list)
    for row in rows[5:]:
        r=table(row,hdr,6);d,m=r['dataset'],r['method']
        if suffix in 'abcd': val=met[d,m][k]
        elif suffix=='e':
            val=met[d,m]['FPR']-met[d,'CREST']['FPR']
            for col,actual in [('known_FP',met[d,m]['known_FP']),('known_TN',met[d,m]['known_TN']),('known_FPR',met[d,m]['FPR']),('CREST_FPR',met[d,'CREST']['FPR'])]:cmp(sn+' paired FPR components',d+'/'+m+'/'+col,r[col],actual)
        else:
            val=parts[d,m]['BPMS' if suffix=='f' else 'cluster_abs_diff']
        groups[m].append(val);cmp(sn+' underlying',d+'/'+m,r[k],val)
    for row in rows[5:]:
        if row[0] is None:continue
        vals=groups[row[0]]
        for j,nv in enumerate([len(vals),np.mean(vals),*np.quantile(vals,[.25,.75])],1):cmp(sn+' summaries',row[0]+'/'+hdr[j],row[j],nv)
# S2 row keys from original historical atlas ID dictionary, then fresh per-group calls.
sf=next((root/'scRareCell/paper_figures/Supplementary/runs/SF02').glob('20261103_032432*/source_data'))
catalog={r['type_id']:(r['dataset'],r['true_label']) for r in df(sf/'type_catalog.csv').to_dict('records')}
_,rr=sheets(source,'Supp. Fig. 2')
assert len(rr)==347 and len({x['type_id'] for x in rr})==347
for r in rr:
    key=catalog[r['type_id']];n,total,vals=pertype[key]
    cmp('S2 type metadata',r['type_id']+'/dataset',r['dataset'],key[0])
    cmp('S2 type metadata',r['type_id']+'/count',r['n_true'],n)
    cmp('S2 type metadata',r['type_id']+'/prevalence',r['prevalence'],n/total)
    for m,v in vals.items():cmp('S2 per-type per-method recall, including blank predictions',r['type_id']+'/'+m,r[m],v)
# Figure 3a, entire long detection section and three supporting blocks.
a=list(source['Fig. 3a'].values)
for row in a[5:1325]:
    d,m,k,value,state=row[1:6];cmp('Fig3a detection long',f'{d}/{m}/{k}',value,met[d,m][k]);cmp('Fig3a detection states',f'{d}/{m}/{k}',state=='available',met[d,m][k] is not None)
for row in a[1330:1341]:
    r=table(row,a[1329]);m=r['method']
    for k in dtmetrics:cmp('Fig3a method means',m+'/'+k,r[k],np.mean(available(m,k,dat.index)))
    if m in pmethods:
        vp=[z['BPMS'] for (d,n),z in parts.items() if n==m];cmp('Fig3a BPMS mean',m,r['BPMS'],np.mean(vp),1e-8)
for row in a[1346:1366]:
    r=table(row,a[1345]);d=r['dataset']
    for m in method_order:cmp('Fig3a F1 matrix',d+'/'+m,r[m],met[d,m]['F1'])
for row in a[1371:1511]:
    r=table(row,a[1370]);d,m=r['dataset'],r['method']
    cmp('Fig3a per-dataset NMI',d+'/'+m,r['NMI'],nmis.get((d,m)),5.1e-7)
for row in a[1516:1586]:
    r=table(row,a[1515]);d,m=r['dataset'],r['method']
    for k in r.keys()-{'dataset','method'}:cmp('Fig3a partition long historical fields',d+'/'+m+'/'+k,r[k],bp_old[d,m][k])
for row in a[1330:1341]:
    r=table(row,a[1329]);m=r['method'];vs=[v for (d,who),v in nmis.items() if who==m]
    cmp('Fig3a NMI method means',m,r['NMI'],np.mean(vs) if vs else None,5.1e-7)
# Figure 3b all retinal cells; both raw ID and alternate ID, printed label and cluster inputs.
b=list(source['Fig. 3b'].values);hh=b[4];frame=pd.DataFrame(b[5:41587],columns=hh).set_index('cell_id',drop=False);truth=lab[retiname].set_index('cell_id',drop=False);assert frame.index.is_unique and set(frame.index)==set(truth.index)
frame=frame.loc[truth.index]
def series_check(group,name,a,b):
    sa=pd.Series(a,dtype=object).reset_index(drop=True);sb=pd.Series(b,dtype=object).reset_index(drop=True)
    eq=(sa.astype('string').fillna('<NA>')==sb.astype('string').fillna('<NA>'))
    cmp(group,name,int(eq.sum()),len(eq))
series_check('Fig3b identity and truth (all cells)', 'alternate ID',frame['cell_id_alt'],truth.cell_id_alt)
series_check('Fig3b identity and truth (all cells)', 'reference label',frame['reference_cluster'],truth.true_label)
series_check('Fig3b identity and truth (all cells)', 'reference rare',frame['reference_is_rare'],flag(truth.is_rare))
retcol={}
for m in method_order:
    cols=frame[m+'_is_rare_pred'];cl=frame[m+'_cluster']
    if m not in retina_pred:
        cmp('Fig3b unavailable full columns',m+'/flag-empty',int(cols.isna().sum()),len(cols))
        cmp('Fig3b unavailable full columns',m+'/cluster-empty',int(cl.isna().sum()),len(cl));continue
    p=retina_pred[m]
    series_check('Fig3b saved method flags (all cells)',m,cols,flag(p.is_rare_pred))
    choices=[]
    for c in p:
        if c not in ('predicted_label','predicted_cluster','cluster','cluster_pred','cluster_id'):continue
        values=p[c].astype(str).reset_index(drop=True)
        if values.equals(cl.astype(str).reset_index(drop=True)):choices.append(c)
    if choices:retcol[m]={'source':choices}
    elif cl.astype(str).nunique()==1 and cl.astype(str).iloc[0]=='-1':retcol[m]={'constant_placeholder':'-1'}
    else:retcol[m]={'matches':False,'observed_fields':list(p.columns)}
for row in b[41592:41603]:
    r=table(row,b[41591]);m=r['method'];cmp('Fig3b method counts',m+'/n',r['n_cells'],len(frame) if m in retina_pred else None)
    cmp('Fig3b method counts',m+'/rare',r['n_pred_rare'],int(sum(flag(retina_pred[m].is_rare_pred))) if m in retina_pred else None)
for row in b[41608:41647]:
    r=table(row,b[41607]);t=str(r['cluster_id']);n=int((truth.true_label==t).sum())
    cmp('Fig3b reference population sizes',t+'/cells',r['n_cells'],n);cmp('Fig3b reference population sizes',t+'/fraction',r['fraction'],n/len(frame))
    cmp('Fig3b reference population sizes',t+'/rare',r['is_benchmark_rare'],n/len(frame)<.05)
coord={}
figroot=root/'scRareCell/paper_figures/Figure3_real'
for file in [figroot/'cache/rare_only_shared_umap/GSE63473_Retina_shared_umap.csv',figroot/'final/Figure3B_rank1_visual_screen/GSE63473_Retina/GSE63473_Retina_screen_umap_coordinates.csv',figroot/'tables/Figure3B_Retina_UMAP_vs_tSNE/Retina_UMAP_tSNE_plot_coordinates.csv']:
    q=pd.read_csv(file);q.columns=q.columns.str.lower();q=q.set_index('cell_id')
    keys=frame.index if set(q.index)==set(frame.index) else frame.cell_id_alt if set(q.index)==set(frame.cell_id_alt) else None
    if keys is not None:
        coord[str(file.relative_to(root))]=float(np.max(np.abs(q.loc[keys,['umap1','umap2']].to_numpy()-frame[['UMAP1','UMAP2']].to_numpy(dtype=float))))
    else:coord[str(file.relative_to(root))]='IDs differ'
expected_cells=len(frame)
for m in retina_pred:cmp('Fig3b saved method partition or display labels (all cells)',m,True,'source' in retcol[m] or 'constant_placeholder' in retcol[m])
assert len(coord)>0 and any(v==0 for v in coord.values())
stat={'workbook_sha256':{f.name:he(f) for f in sorted(books.glob('*.xlsx'))},'checks':stats,'exceptions_first_six_per_test':bad,'partition_direct_count':len(parts),'nmi_direct_count':len(nmis),'retina_methods_source_columns':retcol,'retina_coordinate_candidates_max_abs_error':coord,'retina_cells':len(frame),'retina_available_flag_values':len(frame)*len(retina_pred)}
(out/'real_publication_checks.json').write_text(json.dumps(stat,indent=2,ensure_ascii=False)+'\n')
pd.DataFrame([{'scope':k,**v} for k,v in stats.items()]).to_csv(out/'real_publication_checks.tsv',sep='\t',index=False)
print('AUDIT',len(stats),'bad',[(g,x['mismatch_count']) for g,x in stats.items() if x['mismatch_count']],'sample',bad[:9],'partition',len(parts),'NMI',len(nmis),'retina',retcol,'coords',coord,flush=True)
