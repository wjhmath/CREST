from pathlib import Path
from collections import Counter
import os,sys,json,csv,gzip,hashlib
import h5py,numpy as np,pandas as pd
out=Path(sys.argv[1]);root=Path('/home/liyang/BioJiaheWang/RARECELL')
os.chdir(root)
audit=root.parent/'CREST_repository_audit/step01_20261207'
book=pd.read_csv(audit/'benchmarks_runs.tsv',sep='\t',dtype=str,keep_default_na=False)
book=book.loc[book.experiment.eq('FINAL20')]
freeze=next(Path('scRareCell/paper_figures/Supplementary/runs/SF02').glob('20261103_032432*'))
locks=json.loads((freeze/'INPUT_SHA256.json').read_text())
unknown={'miss','missing','unknown','unassigned','unannotated','nan','none','na',''}
defs={
'Crohn':('process_Crohn.py','MTX 与条码、基因表组装，按共同细胞匹配 Effi_metadata2 的 cell_type。','输出名和原目录吻合'),
'GSE103322':('process_GSE103322.py','头颈肿瘤单表中构造 cell_type，剔除 Unknown，按表达列顺序对齐。','输出名和原目录吻合'),
'GSE103354':('','原始 trachea UMI 表与最终 H5AD 均在；同名 process_GSE103354.py 实际读取并输出 GSE93374。上游生产者尚未确认。','生产脚本待定位'),
'GSE115469':('process_GSE115469.py','表达列为细胞，按 CellClusterType 的 CellType 写入 cell_type。','输出名和原目录吻合'),
'GSE119531':('process_GSE119531.py','合并 UUO 表达列与注释记录，以 CellType 形成参考标签。','输出名和原目录吻合'),
'GSE139658':('process_GSE139658.py','汇合 raw_dge 表达与 Figure6 元数据，将 CellType 写入 cell_type。','输出名和原目录吻合'),
'GSE150580':('process_GSE150580.py','使用乳腺 RNAcounts 与配套元数据，从脚本指定的标签列写入 cell_type，输出带 Mammary 后缀。','输出名和原目录吻合'),
'GSE159115_normal':('process_GSE159115.py','读取中间 GSE159115.h5ad，去除 normal 注释条码末尾批次后缀并按交集选择细胞。完整原始 H5→中间 H5AD 的生产者待定位。','定位最后分组步骤；更早上游待定位'),
'GSE164378':('process_GSE164378.py','定位 3P RNA/元数据→GSE164378.h5ad 的脚本；实际读 GSE164378_refined.h5ad，refined 差异的生成程序未在候选代码中定位。','仅定位前序步骤'),
'GSE194122_BMMC':('process_GSE194122.py','读取已处理的多模态 BMMC H5AD；检查 GEX 特征与 counts 或 raw 槽，写 BMMC 工作矩阵。起点为外部已处理对象。','输出名和原目录吻合'),
'GSE194122_Bench3':('process_GSE194122.py|split_neurips_GSE194122.py','先由已处理多模态输入形成 BMMC，再按 split 脚本的批次规则写 GSE194122_PBMC_Bench_3.h5ad。','两级路径吻合；起点为外部已处理对象'),
'GSE223155':('process_GSE223155.py','读取作者 v2 counts.tsv 与 metadata.tsv，按细胞 ID 交集转置为稀疏矩阵，按作者标签列填 cell_type。该脚本未读取同目录 10x 单样本 H5。','输出名和原目录吻合'),
'GSE45719':('process_GSE45719.py','汇合单细胞表达文件，按细胞名分配胚胎阶段标签。','输出名和原目录吻合'),
'GSE63473_Retina':('process_GSE63473.py','按批次构造条码并合并读数，与 retina_clusteridentities 按 ID 取交集；正式基准指向 Retina_Labeled。另一个 fix_batch7 产生 Retina_full。','输出版本与链接吻合；另有 full 分支'),
'GSE67835':('process_GSE67835.py','按逐细胞 CSV 组装表达，再以 gsm_celltype 注释各细胞。','输出名和原目录吻合'),
'GSE84133':('process_GSE84133.py','读取匹配 *human*.csv.gz 的人胰腺样本，保留批次与标签再合并。','输出名和原目录吻合'),
'GSE93374':('process_GSE93374.py|process_GSE103354.py','两个现场脚本均声明读取同一份 DGE/元数据并写 GSE93374.h5ad；仅凭脚本名无法确认最后写入者。','多个同输出生产候选'),
'PBMC3k':('process_PBMC3k.py|step1_export_labels.R|step2_merge_data.py','两个入口分别使用 Scanpy PBMC3k/louvain 加 CCR7 划分，或 10x 文件合并 Seurat 标签。相同输出名的历史调用需单独核对。','多条候选来源'),
'Pollen':('process_Pollen.py','读取 linear TPM，按样本名及映射表生成 cell_type，写细胞×基因对象。','输出名和原目录吻合'),
'Tonsil':('process_Tonsil.py|python process_Tonsil.py','读取 10x 矩阵，按条码与 HumanTonsil_metadata 取交集，以 cluster 为 cell_type；有两份近似处理脚本。','多个同输出生产候选')}
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False,low_memory=False)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def flag(x):
    d=x.str.strip().str.lower().map({'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0})
    assert d.notna().all()
    return d.to_numpy(np.int8)
def val(obj):
    if isinstance(obj,h5py.Group):
        cats=val(obj['categories']);codes=obj['codes'][:]
        return np.array([cats[i] if i>=0 else '' for i in codes],dtype=object)
    if obj.dtype.kind in 'SO': return obj.asstr()[:]
    return obj[:].astype(str)
def save(name,rows): pd.DataFrame(rows).to_csv(out/name,index=False,sep='\t')
raw_records={};ds_rows=[];meth_rows=[];alln=0
for ds,subset in book.groupby('dataset',sort=False):
    sample=subset.loc[subset.method.eq('scRareCell')].iloc[0]; truth=read(sample.label_csv);calls=read(sample.calls_source)
    summary=read(sample.metric_source)
    keys=['cell_id','cell_id_alt','true_label']
    assert all(truth[k].str.strip().equals(calls[k].str.strip()) for k in keys)
    y=flag(truth.is_rare);known=~truth.true_label.str.strip().str.lower().isin(unknown).to_numpy()
    assert np.array_equal(y,flag(calls.is_rare)) and np.array_equal(known,flag(calls.annotated))
    mappedtype=truth.true_label.str.strip().map(truth.true_label.str.strip().value_counts()).to_numpy()/len(truth)<0.05
    rare_diff=int(np.sum(mappedtype[known]!=y[known]))
    assert len(truth)==len(calls) and truth.cell_id.is_unique and rare_diff==0
    labelhash=digest(sample.label_csv); assert locks[str(root/sample.label_csv)]['sha256']==labelhash
    f=Path(sample.h5ad);have={}
    with h5py.File(f,'r') as h:
        o=h['obs'];oi=val(o[o.attrs['_index']]); colmatches=[k for k in keys[:2] if np.array_equal(oi,truth[k])]
        if not colmatches:colmatches=['仅集合：'+k for k in keys[:2] if set(oi)==set(truth[k])]
        nvar=len(h['var'][h['var'].attrs['_index']])
        candidates=[k for k in o if k!=o.attrs['_index'] and any(a in k.lower() for a in ('type','label','cluster','stage','class','annotation','louvain','leiden'))]
        if colmatches:
            col=colmatches[0].replace('仅集合：','')
            match=truth.set_index(col).loc[list(oi),'true_label'].astype(str).str.strip().to_numpy()
            for k in candidates:
                try:have[k]=int((np.array([str(x).strip() for x in val(o[k])])==match).sum())
                except (ValueError,KeyError): pass
    scripts,transform,level=defs[ds]
    scripts=[Path('process')/p for p in scripts.split('|') if p]
    token=ds.split('_')[0];rawroots=sorted(Path('data/yuanshi').glob(token+'*'))
    rawset=sorted({q for p in rawroots for q in ([p] if p.is_file() else p.rglob('*')) if q.is_file()})
    for p in rawset:
        if p not in raw_records:raw_records[p]=[[],p.stat().st_size,'']
        raw_records[p][0].append(ds)
    ds_rows.append(dict(dataset=ds,raw_path_candidates=' | '.join(map(str,rawroots)),raw_files_under_candidates=len(rawset),source_scripts=' | '.join(map(str,scripts)),scripts_sha256=' | '.join(digest(p) for p in scripts),source_scope=level,script_transform=transform,benchmark_h5ad=str(f),resolved_matrix=str(f.resolve().relative_to(root)),h5ad_sha256=digest(f),n_cells=len(oi),n_features=nvar,h5ad_ID_columns=' | '.join(colmatches),h5ad_annotation_column_agreement=json.dumps(have,ensure_ascii=False),fully_matching_obs_columns=' | '.join(k for k,v in have.items() if v==len(truth)),benchmark_labels=sample.label_csv,label_sha256=labelhash,label_matches_frozen_hash=True,calls=sample.calls_source,calls_sha256=digest(sample.calls_source),cells_annotated=int(known.sum()),excluded=int((~known).sum()),reference_rare_rule_mismatches=rare_diff))
    for _,s in subset.iterrows():
        m=s.method; sf=summary.loc[summary.dataset.eq(ds)&summary.method.eq(m)].iloc[0]
        ck=dict(dataset=ds,method=m,status=sf.state,result_csv=s.result_csv,historical_mapping=sf.mapping)
        if not sf.mapping:
            assert not (root/s.result_csv).is_file() and calls[m].str.strip().isin(['','NA','nan','NaN']).all(), (ds,m)
            ck.update(evidence="冻结表无可用预测，逐细胞列全缺失，标准路径未发现预测");meth_rows.append(ck);continue
        pred=read(s.result_csv);position=[];names=[]
        assert len(pred)==len(truth)
        for tk in ('cell_id','cell_id_alt'):
            t=pd.Index(truth[tk].str.strip())
            if t.has_duplicates or (t=='').any():continue
            for pk in ('cell_id','cell_id_obs'):
                if pk not in pred:continue
                pidx=pd.Index(pred[pk].str.strip())
                if pidx.has_duplicates or (pidx=='').any():continue
                idx=t.get_indexer(pidx)
                if (idx>=0).all():position.append(idx);names.append(pk+' -> '+tk)
        assert len(position)>0 and names[0]==sf.mapping and all(np.array_equal(position[0],v) for v in position), (ds,m,names,sf.mapping)
        orig=np.empty(len(pred),np.int8);orig[position[0]]=flag(pred.is_rare_pred)
        mism=int((orig!=flag(calls[m])).sum());assert mism==0,(ds,m,mism)
        by=Counter(zip(y[known].tolist(),orig[known].tolist()))
        counts={'TP':by[1,1],'FP':by[0,1],'FN':by[1,0],'TN':by[0,0]}
        assert all(int(float(sf['known_'+k]))==v for k,v in counts.items()),(ds,m)
        hsh=digest(s.result_csv);assert hsh==locks[str(root/s.result_csv)]['sha256']
        f1=2*counts['TP']/(2*counts['TP']+counts['FP']+counts['FN'])
        assert abs(f1-float(sf.known_F1))<1e-11
        ck.update(evidence="完整唯一双向 ID 映射；每细胞原预测、冻结判定、混淆计数和输入哈希均吻合",actual_equivalent_mappings=' | '.join(names),result_sha256=hsh,matched_rows=len(pred),different_binary_calls=mism,annotated_n=int(known.sum()),**counts,F1=f1)
        meth_rows.append(ck);alln+=len(pred)
    print(ds,len(truth),colmatches,[(k,v) for k,v in have.items() if v==len(truth)],flush=True)
save('real_datasets.tsv',ds_rows);save('real_prediction_checks.tsv',meth_rows)
print('PAIR_SUMMARY',len(meth_rows),sum('F1' in r for r in meth_rows),alln,'RAW',len(raw_records),sum(r[1] for r in raw_records.values()),flush=True)
for n,(p,row) in enumerate(sorted(raw_records.items())):
    row[2]=digest(p)
save('real_raw_files.tsv',[dict(dataset_candidates=' | '.join(v[0]),raw_path=p,size_bytes=v[1],sha256=v[2]) for p,v in sorted(raw_records.items())])
summary=dict(datasets=len(ds_rows),cells=sum(d['n_cells'] for d in ds_rows),annotated_cells=sum(d['cells_annotated'] for d in ds_rows),input_label_sha_verified=len(ds_rows),h5ad_ids_mapped=sum(bool(d['h5ad_ID_columns']) for d in ds_rows),h5ad_annotation_exact=sum(bool(d['fully_matching_obs_columns']) for d in ds_rows),available=sum('F1' in r for r in meth_rows),unavailable=sum('F1' not in r for r in meth_rows),individual_raw_frozen_calls_compared=alln,individual_mismatches=0,raw_file_candidates=len(raw_records),raw_current_fingerprinted_bytes=sum(r[1] for r in raw_records.values()),source_script=str(freeze/'SCRIPT_USED.py'),source_script_sha256=digest(freeze/'SCRIPT_USED.py'),frozen_manifest=str(freeze/'INPUT_SHA256.json'),frozen_manifest_sha256=digest(freeze/'INPUT_SHA256.json'))
(out/'real_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
print('TRACE',summary,flush=True)
