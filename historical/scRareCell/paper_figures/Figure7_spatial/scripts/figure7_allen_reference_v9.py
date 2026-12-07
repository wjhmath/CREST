#!/usr/bin/env python3
"""Allen WMB computational reference, then frozen scRareCell concordance (NOT truth)."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, zipfile
from pathlib import Path
import anndata as ad, h5py, numpy as np, pandas as pd, requests
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DS='XeniumPrime5K_MouseBrain_XOA300'
BASE='https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/mapmycells/WMB-10X/20240831/'
FILES=['mouse_markers_230821.json','precomputed_stats_ABC_revision_230821.h5']
LEVEL={'class':'CCN20230722_CLAS','subclass':'CCN20230722_SUBC'}
N=62455

def check(x,err):
    if not bool(x): raise RuntimeError(err)

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''): h.update(b)
    return h.hexdigest()

def jread(p): return json.loads(Path(p).read_text())
def jwrite(p,d):
    p=Path(p); tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)); tmp.replace(p)

def download(name,out,ca):
    out.parent.mkdir(parents=True,exist_ok=True)
    url=BASE+name; stamp=out.with_name(out.name+'.source.json')
    if out.exists():
        check(stamp.exists() and jread(stamp)['sha256']==digest(out),'Unverified reference file: '+str(out))
        print('[REUSE OFFICIAL REF]',name,flush=True); return
    part=out.with_name(out.name+'.part'); ps=out.with_name(out.name+'.partial.json')
    with requests.Session() as sess:
        sess.verify=ca; sess.headers['Accept-Encoding']='identity'
        with sess.get(url,headers={'Range':'bytes=0-0'},stream=True,timeout=(25,120)) as r:
            check(r.status_code==206, f'Range probe failed: {r.status_code} {url}')
            m=re.fullmatch(r'bytes 0-0/(\d+)',r.headers.get('Content-Range',''))
            check(m is not None,'Cannot establish reference file size')
            size=int(m.group(1)); etag=r.headers.get('ETag','')
        check(0<size<16*1024**3,'Unexpected download size')
        check(shutil.disk_usage(out.parent).free>size+1024**3,'Insufficient disk space')
        provenance={'url':url,'size':size,'etag':etag}
        if part.exists(): check(ps.exists() and jread(ps)==provenance,'Previous partial source differs')
        else: jwrite(ps,provenance)
        start=part.stat().st_size if part.exists() else 0
        check(start<=size,'Partial download too large')
        print(f'[DOWNLOAD] {name} {size/1024**3:.2f} GiB, already {start/1024**3:.2f} GiB',flush=True)
        if start<size:
            hdr={'Range':f'bytes={start}-{size-1}'}
            if etag and not etag.startswith('W/'): hdr['If-Match']=etag
            with sess.get(url,headers=hdr,stream=True,timeout=(25,120)) as r:
                check(r.status_code==206 and r.headers.get('Content-Range')==f'bytes {start}-{size-1}/{size}',
                      'Server ignored resume range')
                if etag: check(r.headers.get('ETag')==etag,'Reference changed remotely')
                last=start
                with part.open('ab' if start else 'wb') as f:
                    for b in r.iter_content(4*1024**2):
                        if not b: continue
                        start+=len(b); check(start<=size,'Unexpected download length'); f.write(b)
                        if start-last>=256*1024**2:
                            print(f'  {start/size:.0%} received',flush=True); last=start
        check(part.stat().st_size==size,'Incomplete download, safe .part saved')
    if name.endswith('.h5'):
        with h5py.File(part,'r') as f:
            check({'col_names','taxonomy_tree','sum','n_cells'}.issubset(f),'Invalid Allen H5')
    else: check(isinstance(jread(part),dict),'Invalid Allen marker JSON')
    jwrite(stamp,{**provenance,'sha256':digest(part)}); part.rename(out); ps.unlink(missing_ok=True)
    print('[REFERENCE VERIFIED]',name,flush=True)

def main(fig7,ca,nproc):
    import importlib.metadata as md
    check(md.version('cell_type_mapper')=='1.5.5','Unexpected Allen mapper version')
    prep=fig7/'analysis'/DS/'prepare_v3'
    manifest=jread(prep/'MANIFEST.json')
    for name in ['RNA_COUNTS_PRIMARY.npz','GENES_ALL_5006.csv','metadata_HOLDOUT.csv.gz']:
        check(digest(prep/name)==manifest['outputs'][name],'Prepared data changed: '+name)
    meta=pd.read_csv(prep/'metadata_HOLDOUT.csv.gz',dtype={'model_id':str,'source_cell_id':str})
    genes=pd.read_csv(prep/'GENES_ALL_5006.csv',dtype=str,keep_default_na=False)
    x=sparse.load_npz(prep/'RNA_COUNTS_PRIMARY.npz')
    check(x.shape==(N,5006) and len(meta)==N and len(genes)==5006,'Input dimensions differ')
    check(meta.model_id.is_unique and meta.source_cell_id.is_unique and genes.feature_id.is_unique,'Duplicate identifiers')
    check('gene_column' in genes.columns and np.array_equal(pd.to_numeric(genes.gene_column).to_numpy(), np.arange(5006)),
          'Gene column ordering invalid')
    check(sparse.isspmatrix_csr(x) and x.has_canonical_format,'Raw RNA not canonical CSR')
    check(np.isfinite(x.data).all() and (x.data>=1).all() and (x.data==np.floor(x.data)).all(),'RNA counts invalid')
    check(np.array_equal(np.asarray(x.sum(1)).ravel(),meta.transcript_counts.to_numpy()),'RNA counts/cell IDs differ')
    out=fig7/'analysis'/DS/'allen_reference_v9'; out.mkdir(parents=True,exist_ok=True)
    refdir=fig7/'references'/'Allen_WMB_20240831'; refs=[]
    for name in FILES:
        p=refdir/name; download(name,p,ca); refs.append(p)
    with h5py.File(refs[1],'r') as h:
        names=set(json.loads(h['col_names'][()].decode()))
        tree=json.loads(h['taxonomy_tree'][()].decode())
    overlap=len(set(genes.feature_id)&names)
    print('[SHARED ENSEMBL GENES]',overlap,'/',len(genes),flush=True)
    check(overlap>=1000 and set(LEVEL.values()).issubset(tree['hierarchy']),'Reference gene/taxonomy mismatch')
    query=out/'query_ensembl_raw.h5ad'
    if not query.exists():
        temporary=out/'query_ensembl_raw.incomplete.h5ad'
        check(not temporary.exists(),'Incomplete query file exists; inspect before retry')
        a=ad.AnnData(X=x,obs=pd.DataFrame(index=pd.Index(meta.model_id)),
                     var=pd.DataFrame(index=pd.Index(genes.feature_id)))
        a.write_h5ad(temporary,compression='gzip'); del a; temporary.rename(query)
    a=ad.read_h5ad(query)
    check(a.shape==x.shape and a.obs_names.tolist()==meta.model_id.tolist() and
          a.var_names.tolist()==genes.feature_id.tolist() and sparse.issparse(a.X) and
          (a.X!=x).nnz==0 and len(a.obs.columns)==0 and len(a.obsm)==0,'Reference query changed')
    del a,x
    freeze={'query':digest(query),'reference':{p.name:digest(p) for p in refs},
            'input_manifest':digest(prep/'MANIFEST.json'),'nproc':nproc,'mapper':'1.5.5','bootstrap':100}
    control=out/'FROZEN_MAPPING_INPUTS.json'; mapped=out/'mapping.json'
    if control.exists(): check(jread(control)==freeze,'Frozen mapper input changed')
    else:
        check(not mapped.exists(),'Untracked previous mapping exists'); jwrite(control,freeze)
    if not mapped.exists():
        pending=out/'mapping.pending.json'
        check(not pending.exists(),'A previous mapping is incomplete. Preserve log and inspect before restart')
        (out/'tmp').mkdir(exist_ok=True)
        cfg={'query_path':str(query),'extended_result_path':str(pending),
             'csv_result_path':str(out/'mapping.csv'),'log_path':str(out/'mapper.log'),
             'tmp_dir':str(out/'tmp'),'drop_level':'CCN20230722_SUPT',
             'cloud_safe':False,'map_to_ensembl':False,
             'query_markers':{'serialized_lookup':str(refs[0])},
             'precomputed_stats':{'path':str(refs[1])},
             'type_assignment':{'normalization':'raw','n_processors':nproc,
                'bootstrap_iteration':100,'bootstrap_factor':0.5,
                'rng_seed':11235813,'chunk_size':1000,'min_markers':10}}
        jwrite(out/'mapping_config.json',cfg)
        from cell_type_mapper.cli.from_specified_markers import FromSpecifiedMarkersRunner
        FromSpecifiedMarkersRunner(args=[],input_data=cfg)
        env=os.environ.copy(); env['AIBS_BKP_USE_TORCH']='false'; env['CUDA_VISIBLE_DEVICES']=''
        print('[START ALLEN MAPMYCELLS - RNA ONLY]',flush=True)
        with (out/'mapper_console.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m','cell_type_mapper.cli.from_specified_markers',
                                   '--input_json',str(out/'mapping_config.json')],env=env,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in proc.stdout: print(line,end='',flush=True); log.write(line); log.flush()
            check(proc.wait()==0,'Allen mapping stopped. Review mapper_console.log')
        check(pending.exists() and len(jread(pending).get('results',[]))==N,'Incomplete mapper result')
        pending.rename(mapped)
    blob=jread(mapped); check(len(blob.get('results',[]))==N,'Mapping result incomplete')
    hierarchy=blob['taxonomy_tree']; rows=[]
    for item in blob['results']:
        record={'model_id':str(item['cell_id'])}
        for level,key in LEVEL.items():
            info=item[key]; label=str(info['assignment'])
            check(label in hierarchy[key],'Unexpected Allen category')
            q=float(info['aggregate_probability']); check(0<=q<=1,'Invalid mapping confidence')
            record[level+'_id']=label
            record[level+'_name']=hierarchy.get('name_mapper',{}).get(key,{}).get(label,{}).get('name',label)
            record[level+'_q']=q
        rows.append(record)
    refs_df=pd.DataFrame(rows); check(refs_df.model_id.is_unique and set(refs_df.model_id)==set(meta.model_id),'Mapped IDs invalid')
    refs_df=refs_df.set_index('model_id').loc[meta.model_id].reset_index()
    refs_df.insert(1,'source_cell_id',meta.source_cell_id.to_numpy())
    refs_df.to_csv(out/'ALLEN_COMPUTATIONAL_REFERENCE.csv.gz',index=False)
    print('[MAPPED]',len(refs_df),'| subclass q>=0.8:',int((refs_df.subclass_q>=.8).sum()),flush=True)
    seeds={}
    for seed in (42,43,44):
        folder=fig7/'runs'/DS/'scRareCell_v4'/f'seed_{seed}'
        check((folder/'COMPLETED_MANIFEST.json').is_file(),'Missing finished seed '+str(seed))
        p=pd.read_csv(folder/'aligned_predictions.csv',dtype=str,keep_default_na=False)
        check(p.model_id.is_unique and set(p.model_id)==set(meta.model_id),'Seed cell IDs differ')
        p=p.set_index('model_id').loc[meta.model_id]
        check(p.source_cell_id.tolist()==meta.source_cell_id.tolist(),'Original cell barcodes differ')
        labels=pd.to_numeric(p.cluster,errors='raise').to_numpy(float)
        check(np.isfinite(labels).all() and np.all(labels==np.floor(labels)),'Invalid cluster labels')
        rr=p.is_rare_pred.str.lower().str.strip()
        check(rr.isin(['true','false','1','0','1.0','0.0']).all(),'Invalid saved T5 rare calls')
        seeds[seed]=(labels.astype(int),rr.isin(['true','1','1.0']).to_numpy())
    evaldest=out/'evaluation'
    check(not evaldest.exists(),'Existing evaluation exists; do not overwrite: '+str(evaldest))
    import tempfile
    evaldir=Path(tempfile.mkdtemp(prefix='evaluation_build_',dir=out))
    print('[EVALUATION WORK DIRECTORY]',evaldir,flush=True)
    focus=[]; recovery=[]; t5=[]; globalstats=[]
    for level in LEVEL:
        refid=refs_df[level+'_id'].to_numpy()
        total=pd.Series(refid).value_counts()
        names=dict(zip(refid,refs_df[level+'_name']))
        for q in (0.,.8):
            good=refs_df[level+'_q'].to_numpy()>=q
            for seed,(label,rare) in seeds.items():
                ct=pd.crosstab(pd.Series(label[good],name='predicted'),pd.Series(refid[good],name='reference'))
                ct=ct.reindex(index=sorted(set(label)),fill_value=0)
                known=ct.sum(1); refn=ct.sum(0)
                unknown=pd.Series(label).value_counts().reindex(ct.index,fill_value=0)-known
                if q==.8: ct.assign(UNCERTAIN=unknown).to_csv(evaldir/f'COUNTS_{level}_seed{seed}.csv')
                for c in ct.index:
                    v=ct.loc[c]
                    if v.sum()>0: t=v.idxmax(); overlap=int(v.max())
                    else: t='UNCERTAIN'; overlap=0
                    if seed==42 and c in [25,26,27,28]:
                        nc=int(known.loc[c]); nt=int(refn.get(t,0))
                        focus.append(dict(level=level,cutoff=q,cluster=int(c),
                            full_n=int(nc+unknown.loc[c]),known_n=nc,uncertain_n=int(unknown.loc[c]),
                            reference=t,reference_name=names.get(t,t),overlap=overlap,
                            precision=overlap/nc if nc else None,recall=overlap/nt if nt else None,
                            F1=2*overlap/(nc+nt) if nc+nt else None))
                for t in ct.columns:
                    v=ct[t].to_numpy(); nt=int(refn[t]); den=known.to_numpy()+nt
                    fs=np.divide(2*v,den,out=np.zeros(len(v),float),where=den>0)
                    i=int(np.argmax(fs)); tp=int(v[i]); nc=int(known.iloc[i]); c=int(ct.index[i])
                    recovery.append(dict(level=level,cutoff=q,seed=seed,reference=t,
                        name=names.get(t,t),ref_all=int(total.get(t,0)),ref_evaluable=nt,
                        best_cluster=c,overlap=tp,precision=tp/nc if nc else None,
                        recall=tp/nt if nt else None,F1=2*tp/(nc+nt) if nc+nt else None))
                for cutoff in (.01,.05):
                    low=set(total.index[total/N<cutoff]); truth=good & np.isin(refid,list(low))
                    tp=int((rare&truth).sum()); fp=int((rare&good&~truth).sum()); fn=int((~rare&truth).sum())
                    t5.append(dict(level=level,q=q,seed=seed,reference_rare_below=cutoff,
                        evaluable=int(good.sum()),uncertain=int((~good).sum()),
                        T5_called_all=int(rare.sum()),TP=tp,FP=fp,FN=fn,
                        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                        F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None))
                globalstats.append(dict(level=level,q=q,seed=seed,evaluable=int(good.sum()),
                    ARI=adjusted_rand_score(refid[good],label[good]) if good.sum()>1 else None,
                    NMI=normalized_mutual_info_score(refid[good],label[good]) if good.sum()>1 else None))
    f=pd.DataFrame(focus); r=pd.DataFrame(recovery); ts=pd.DataFrame(t5); gs=pd.DataFrame(globalstats)
    f.to_csv(evaldir/'FOCUS_C25_C28.csv',index=False)
    r.to_csv(evaldir/'ALL_REFERENCE_TYPES.csv',index=False)
    ts.to_csv(evaldir/'ORIGINAL_T5_RARITY.csv',index=False)
    gs.to_csv(evaldir/'GLOBAL_CONCORDANCE.csv',index=False)
    xy=meta[['x_centroid','y_centroid']].to_numpy(float)
    check(np.isfinite(xy).all(),'Invalid spatial coordinates')
    fig,axs=plt.subplots(4,3,figsize=(10.5,11),squeeze=False)
    col=['#168CA0','#DDA64A','#D56A70','#907FAA']
    for i,c in enumerate([25,26,27,28]):
        row=f[(f.level=='subclass')&(f.cutoff==.8)&(f.cluster==c)].iloc[0]
        known=(refs_df.subclass_id.to_numpy()==row.reference)&(refs_df.subclass_q.to_numpy()>=.8)
        if row.reference=='UNCERTAIN': known=np.zeros(N,bool)
        pred=seeds[42][0]==c
        masks=[known&pred,known&~pred,pred&~known&(refs_df.subclass_q.to_numpy()>=.8),pred&(refs_df.subclass_q.to_numpy()<.8)]
        for j,ax in enumerate(axs[i]):
            ax.scatter(xy[:,0],xy[:,1],s=.1,c='#DFE5E8',lw=0,rasterized=True)
            active=[(known,'#D78068')] if j==0 else [(pred,'#176B8E')] if j==1 else list(zip(masks,col))
            for mask,color in active: ax.scatter(xy[mask,0],xy[mask,1],s=1.5,c=color,lw=0,rasterized=True)
            ax.set(xlim=(xy[:,0].min()-100,xy[:,0].max()+100),ylim=(xy[:,1].max()+100,xy[:,1].min()-100))
            ax.set_aspect('equal'); ax.axis('off')
            ax.set_title(['Allen computational subclass',f'scRareCell C{c}',
                'Overlap / missed / extras / uncertain'][j],loc='left',fontsize=8)
        axs[i,0].text(.01,-.04,str(row.reference_name)[:56],transform=axs[i,0].transAxes,fontsize=7)
    fig.suptitle('Allen atlas reference vs scRareCell | NOT expert cell-level ground truth',fontsize=11)
    fig.subplots_adjust(left=.02,right=.98,top=.94,bottom=.03,hspace=.30,wspace=.05)
    fig.savefig(evaldir/'FOCAL_SPATIAL_REFERENCE.png',dpi=220); plt.close(fig)
    summary='\n'.join(['ALLEN COMPUTATIONAL REFERENCE, NOT EXPERIMENTAL TRUTH',
        '\nFOCUS C25-C28 subclass q=0 and .8\n',
        f[f.level=='subclass'].round(4).to_string(index=False),
        '\nGLOBAL AGREEMENT\n',gs.round(4).to_string(index=False),
        '\nT5 ORIGINAL RARE FLAGS vs atlas subclasses\n',ts[(ts.level=='subclass')&(ts.q==.8)].round(4).to_string(index=False),
        '\nConfidence screen is bootstrap voting strength, NOT calibrated accuracy.'])
    (evaldir/'READBACK.txt').write_text(summary)
    with zipfile.ZipFile(evaldir/'REVIEW_TO_SHARE.zip','w',zipfile.ZIP_DEFLATED) as z:
        for filename in ['READBACK.txt','FOCUS_C25_C28.csv','ALL_REFERENCE_TYPES.csv',
                         'ORIGINAL_T5_RARITY.csv','GLOBAL_CONCORDANCE.csv','FOCAL_SPATIAL_REFERENCE.png']:
            z.write(evaldir/filename,arcname=filename)
    check(not evaldest.exists(),'A concurrent evaluation completed; refusing overwrite')
    evaldir.rename(evaldest)
    print(summary,flush=True)
    print('[DONE]',evaldest/'REVIEW_TO_SHARE.zip',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fig7',type=Path,required=True)
    parser.add_argument('--nproc',type=int,default=4)
    parser.add_argument('--ca',default='/etc/pki/tls/certs/ca-bundle.crt')
    a=parser.parse_args(); check(1<=a.nproc<=8,'nproc must be 1-8')
    check(Path(a.ca).is_file(),'CA file missing')
    for env in ['CURL_CA_BUNDLE','REQUESTS_CA_BUNDLE','SSL_CERT_FILE']: os.environ.pop(env,None)
    main(a.fig7.resolve(),a.ca,a.nproc)
