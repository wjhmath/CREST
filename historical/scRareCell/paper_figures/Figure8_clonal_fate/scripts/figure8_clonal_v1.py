#!/usr/bin/env python3
"""GSE279162: RNA-only discovery before exposure, barcode-based endpoint association.
No gDNA/RNA barcode cross-experiment joins; no synthetic data in scientific outputs.
"""
import argparse, fcntl, functools, gc, gzip, hashlib, importlib, json, os
import runpy, shutil, subprocess, sys, tempfile, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, io

ROOT=Path('/home/liyang/BioJiaheWang/RARECELL')
DS='GSE279162'
SAMPLES=[
 ('GSM8562999','Naive1',3000,75000,20),
 ('GSM8563000','Naive2',3000,60000,20),
 ('GSM8563001','Naive3',2500,50000,15),
 ('GSM8563002','Dabrafenib',2000,30000,15),
 ('GSM8563003','Trametinib',1500,20000,15),
 ('GSM8563004','CoCl2',2500,50000,15),
 ('GSM8563005','Acid',1500,30000,15),
 ('GSM8563006','Cisplatin',1500,20000,20),
 ('GSM8563007','Doxorubicin',1500,20000,20)]
ARMS=[s[1] for s in SAMPLES[3:]]
MARKERS=['CD44','FN1','EGFR','NGFR','AXL','NT5E','JUN','MITF','SOX10','CTSD','SRGN','VMP1']
PARAM=dict(phase1_epochs=30,phase2_epochs=30,batch_size=256,lr=.2,temperature=.5,
 tag_num=50,num_workers=0,n_hvg=2000,n_gini=0,z_dim=128,mask_prob=.3,
 prune_percent=.75,random_prune_percent=0,rare_threshold=.05,print_freq=20,save_freq=999)
AUTHOR_COMMIT='71de88bfd87cd2df3801302994ab9d7d3f78da41'
AUTHOR_FILES={'preprocess_GEX.Rmd':'49762137c21cab681b25fe01e8142fea0d578f5f',
              'preprocess_cDNA_BCs.Rmd':'9ada21750ba2a70dfe6c2da3c3d47299286f6616'}
POLICY=dict(dataset=DS,seed=42,parameters=PARAM,QC=SAMPLES,
 discovery='All QC-passing Naive1/2/3 RNA; no Custom features, clones, outcomes or sample metadata in model',
 barcode='Python implementation of released correlation-combining and multinomial-posterior rules; not independently certified author assignments',
 barcode_parameters=dict(min_cells_for_correlation=100,correlation=.55,posterior=.5,margin=.2),
 state_assignment='>=2 pretreatment cells per barcode lineage; >=80% in one baseline cluster; otherwise unresolved',
 candidate='20 <= cluster size <5% of pretreatment cells AND original T5 rare fraction >=50%',
 figure='All states; no outcome-dependent seed/cluster/parameter choice; displayed clones chosen by BASELINE support',
 endpoint='Observed barcode descendants in endpoint scRNA-seq; not detected DOES NOT mean death/sensitivity',
 sampling='Counts and detection depend on endpoint sampling and pretreatment clone size; no survival probabilities, clinical prediction or p-values',
 repetitions='Three untreated libraries and six parallel treatment arms; not three independent animals or six replicate validations',
 interpretation='Study reanalysis; no claim of discovering CD44 biology anew')


def need(ok,msg):
    if not bool(ok): raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''): h.update(b)
    return h.hexdigest()
def load(p): return json.loads(Path(p).read_text())
def canonical(x): return json.loads(json.dumps(x,sort_keys=True,allow_nan=False))
def dump(p,x):
    p=Path(p); t=p.with_name(p.name+'.writing')
    t.write_text(json.dumps(canonical(x),indent=2,ensure_ascii=False)); t.replace(p)
def verify(folder):
    m=load(folder/'MANIFEST.json')
    for n,h in m['files'].items():
        p=(folder/n).resolve()
        need(folder.resolve() in p.parents and p.is_file() and sha(p)==h,'Changed/missing output: '+str(p))
    return m

def finish(stage,target,signature):
    dump(stage/'MANIFEST.json',dict(signature=signature,files={str(p.relative_to(stage)):sha(p) for p in stage.rglob('*') if p.is_file()}))
    need(not target.exists(),'Output already exists: '+str(target)); stage.rename(target)
def reuse(target,signature):
    if not target.exists(): return False
    need(verify(target)['signature']==canonical(signature),'Completed-stage protocol changed: '+str(target))
    print('[REUSE VERIFIED]',target,flush=True); return True


def download(url,p,gz=False,blob=None):
    import requests
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); receipt=p.with_name(p.name+'.json')
    if p.exists():
        need(receipt.is_file(),'Untracked download exists: '+str(p))
        r=load(receipt); need(r['url']==url and r['sha256']==sha(p),'Downloaded source changed')
        return
    for k in ['CURL_CA_BUNDLE','REQUESTS_CA_BUNDLE','SSL_CERT_FILE']:
        os.environ.pop(k,None)
    ca=next((x for x in ['/etc/pki/tls/certs/ca-bundle.crt','/etc/ssl/certs/ca-certificates.crt'] if Path(x).is_file()),None)
    if ca is None:
        import certifi
        ca=certifi.where()
    part=p.with_name(p.name+'.part')
    for attempt in range(3):
        try:
            print('[DOWNLOAD]',p.name,'attempt',attempt+1,flush=True)
            with requests.get(url,stream=True,timeout=(30,120),verify=ca,
                 headers={'Accept-Encoding':'identity','User-Agent':'scRareCell-source-audit/1.0'}) as r:
                r.raise_for_status(); need(r.status_code==200,'Full-file request not satisfied')
                count=0
                with part.open('wb') as f:
                    for b in r.iter_content(1024**2):
                        if b:
                            count+=len(b); need(count<=512*1024**2,'Single-file download exceeds512MiB')
                            f.write(b)
                expected=r.headers.get('Content-Length')
                need(expected is None or count==int(expected),'Incomplete download')
            if gz:
                with gzip.open(part,'rb') as f:
                    while f.read(4*1024**2): pass
            if blob:
                b=part.read_bytes()
                need(hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==blob,'Author code Git blob differs')
            record=dict(url=url,sha256=sha(part),bytes=part.stat().st_size,
                        integrity='HTTPS + local SHA256; gzip CRC where applicable; not a publisher-provided SHA256')
            part.replace(p); dump(receipt,record); return
        except Exception:
            if attempt==2: raise
            time.sleep(3*(attempt+1))


def lineage_assign(B,names):
    """Cells x barcode counts. Sparse counterpart of the released R equations."""
    B=B.tocsr().astype(float); B.eliminate_zeros(); names=np.asarray(names,str)
    keep=np.asarray(B.sum(0)).ravel()>0; B=B[:,keep].tocsr(); names=names[keep]
    n,k=B.shape; need(n>=2 and k>=2,'Insufficient barcode information')
    frequent=np.flatnonzero(B.getnnz(axis=0)>=100)
    need(len(frequent)<=4000,'Large barcode-correlation matrix; review before allocation')
    groups=[]; owner={}
    if len(frequent)>1:
        A=B[:,frequent]; sums=np.asarray(A.sum(0)).ravel()
        cov=(A.T@A).toarray()-np.outer(sums,sums)/n
        sd=np.sqrt(np.maximum(np.diag(cov),0)); need((sd>0).all(),'Constant frequent barcode')
        corr=cov/sd[:,None]/sd[None,:]
        # R upper-triangle traversal is column-major.
        for j in range(len(frequent)):
            for i in np.flatnonzero(corr[:j,j]>=.55):
                pair=[int(frequent[i]),int(frequent[j])]; existing={owner[x] for x in pair if x in owner}
                need(len(existing)<=1,'Author merging procedure would stop on overlapping groups; inspect barcode source')
                if not existing: groups.append(set()); group=len(groups)-1
                else: group=next(iter(existing))
                groups[group].update(pair)
                for x in pair: owner[x]=group
    representatives=np.arange(k)
    for group in groups:
        representatives[list(group)]=min(group)
    unique=np.unique(representatives); new=np.searchsorted(unique,representatives)
    M=sparse.csr_matrix((np.ones(k),(np.arange(k),new)),shape=(k,len(unique)))
    merged=B@M; merged=merged.tocsr(); merged.sort_indices()
    mapping=pd.DataFrame({'source_barcode':names,'barcode_lineage':names[representatives]})
    names=names[unique]; B=merged; k=B.shape[1]
    need(k>=2,'Only one merged lineage')
    depth=np.asarray(B.sum(1)).ravel(); mx=B.max(axis=1).toarray().ravel()
    coo=B.tocoo(); win=coo.data==mx[coo.row]
    wc=np.bincount(coo.col[win],minlength=k)
    weighted=coo.data/(depth[coo.row]+1.)
    ws=np.bincount(coo.col[win],weights=weighted[win],minlength=k)
    total=np.bincount(coo.col,weights=weighted,minlength=k)
    need((wc<n).all(),'No nonwinning cells for one lineage')
    b0=(total-ws)/(n-wc); b1=ws[wc>0]/wc[wc>0]
    positive=b0[b0>1e-8]; need(len(positive)>0 and len(b1)>0,'Cannot estimate barcode background')
    lo,hi=np.quantile(positive,[.02,.98]); lg=np.log(b1.mean()/np.clip(b0,lo,hi))
    result=[]
    for i in range(n):
        a,b=B.indptr[i:i+2]; jj=B.indices[a:b]; vv=B.data[a:b]
        if len(jj)==0:
            result.append(('',0.,0.,0)); continue
        scores=vv*lg[jj]; missing=k-len(jj); upper=max(float(scores.max()),0. if missing else -np.inf)
        den=float(np.exp(scores-upper).sum()+missing*np.exp(-upper))
        order=np.argsort(scores); best=int(order[-1]); second=float(scores[order[-2]]) if len(order)>1 else -np.inf
        if missing: second=max(second,0.)
        p=float(np.exp(scores[best]-upper)/den); p2=float(np.exp(second-upper)/den)
        tag=str(names[jj[best]]) if p>=.5 and p-p2>=.2 else ''
        result.append((tag,p,p-p2,int(depth[i])))
    return pd.DataFrame(result,columns=['barcode_lineage','posterior','posterior_margin','barcode_counts']),mapping


def prepare(root,work):
    import anndata as ad
    raw=work/'sources'; raw.mkdir(parents=True,exist_ok=True)
    for name,blob in AUTHOR_FILES.items():
        download(f'https://raw.githubusercontent.com/dylanschaff/Schaff_manuscript/{AUTHOR_COMMIT}/{name}',raw/name,blob=blob)
    for gsm,name,*_ in SAMPLES:
        for tail in ['barcodes.tsv.gz','features.tsv.gz','matrix.mtx.gz']:
            fn=f'{gsm}_{name}_filtered_{tail}'
            url=f'https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{fn}'
            download(url,raw/fn,gz=True)
    signatures={p.name:sha(p) for p in raw.iterdir() if p.is_file() and p.suffix in ['.gz','.Rmd']}
    sig=dict(policy=POLICY,script=sha(__file__),sources=signatures)
    target=work/'prepared'
    if reuse(target,sig): return
    need(shutil.disk_usage(work).free>8*1024**3,'Need >=8GiB free for processing')
    tmp=Path(tempfile.mkdtemp(prefix='prepare_',dir=work)); matrices=[]; bars=[]; meta=[]; qct=[]
    genes=None; barcode_names=None
    try:
        for sample_index,(gsm,name,ming,maxn,maxmt) in enumerate(SAMPLES):
            stem=raw/f'{gsm}_{name}_filtered_'
            f=pd.read_csv(str(stem)+'features.tsv.gz',sep='\t',header=None,dtype=str,keep_default_na=False)
            cells=pd.read_csv(str(stem)+'barcodes.tsv.gz',sep='\t',header=None,dtype=str,keep_default_na=False)
            need(f.shape[1]==3 and cells.shape[1]==1 and cells[0].is_unique,'Unexpected10x schema')
            f.columns=['feature_id','symbol','feature_type']
            need(set(f.feature_type)=={'Gene Expression','Custom'},'Expected Gene Expression + Custom; stop instead of guessing barcode features')
            with gzip.open(str(stem)+'matrix.mtx.gz','rb') as z: counts=io.mmread(z).tocsr().T.tocsr()
            need(counts.shape==(len(cells),len(f)),'10x dimensions disagree')
            counts.sum_duplicates(); counts.eliminate_zeros()
            need(np.isfinite(counts.data).all() and (counts.data>0).all() and (counts.data==np.floor(counts.data)).all(),'Counts not nonnegative integers')
            gf=f[f.feature_type.eq('Gene Expression')].copy(); bf=f[f.feature_type.eq('Custom')].copy()
            need(gf.feature_id.is_unique and bf.feature_id.is_unique and bf.symbol.is_unique,'Duplicate feature identities')
            X=counts[:,gf.index].tocsr(); C=counts[:,bf.index].tocsr(); del counts
            if genes is None: genes=gf.reset_index(drop=True); barcode_names=bf.reset_index(drop=True)
            gi=pd.Index(gf.feature_id).get_indexer(genes.feature_id); bi=pd.Index(bf.feature_id).get_indexer(barcode_names.feature_id)
            need(len(gf)==len(genes) and len(bf)==len(barcode_names) and (gi>=0).all() and (bi>=0).all(),'Feature universes differ; no automatic cross-library relabeling')
            need(gf.iloc[gi].symbol.tolist()==genes.symbol.tolist() and bf.iloc[bi].symbol.tolist()==barcode_names.symbol.tolist(),'Same feature ID has conflicting names')
            X=X[:,gi].tocsr(); C=C[:,bi].tocsr()
            total=np.asarray(X.sum(1)).ravel(); n_genes=X.getnnz(axis=1); mt=genes.symbol.str.startswith('MT-').to_numpy()
            need(mt.sum()>=5,'Mitochondrial symbol mapping unavailable')
            pct=100*np.asarray(X[:,mt].sum(1)).ravel()/np.maximum(total,1)
            good=(n_genes>ming)&(total<maxn)&(pct<maxmt)
            md=pd.DataFrame(dict(model_id=gsm+'::'+cells[0],sample=name,gsm=gsm,cell_barcode=cells[0],
                RNA_counts=total,genes_detected=n_genes,percent_mt=pct,QC_pass=good,pretreatment=sample_index<3))
            md.to_csv(tmp/f'QC_{name}.csv.gz',index=False)
            need(good.sum()>50,'Too few QC-passing cells in '+name)
            qct.append(dict(sample=name,raw_cells=len(good),pass_cells=int(good.sum()),RNA_features=len(gf),barcode_features=len(bf)))
            meta.append(md.loc[good].copy()); bars.append(C[good].tocsr())
            if sample_index<3: matrices.append(X[good].tocsr())
            print('[QC]',name,int(good.sum()),'/',len(good),flush=True)
            del X,C; gc.collect()
        m=pd.concat(meta,ignore_index=True); need(m.model_id.is_unique,'Cell IDs collide')
        B=sparse.vstack(bars,format='csr'); del bars; gc.collect()
        sparse.save_npz(tmp/'BARCODE_COUNTS_ALL_QC.npz',B)
        print('[BARCODES] Apply published assignment rules; no barcodes enter model',flush=True)
        assignments,mapping=lineage_assign(B,barcode_names.feature_id.to_numpy()); del B; gc.collect()
        assignments.insert(0,'model_id',m.model_id.to_numpy()); m=m.merge(assignments,on='model_id',validate='one_to_one')
        m.to_csv(tmp/'CELL_LINEAGE_HOLDOUT.csv.gz',index=False); mapping.to_csv(tmp/'BARCODE_MERGE_MAP.csv.gz',index=False)
        baseline=m[m.pretreatment].copy(); X=sparse.vstack(matrices,format='csr'); del matrices
        need(len(baseline)==X.shape[0] and X.shape[1]==len(genes),'Baseline order/shape mismatch')
        nonzero=np.asarray(X.sum(0)).ravel()>0; X=X[:,nonzero].astype('float32'); genes=genes.loc[nonzero].reset_index(drop=True)
        a=ad.AnnData(X=X,obs=pd.DataFrame(index=pd.Index(baseline.model_id)),var=pd.DataFrame(index=pd.Index(genes.feature_id)))
        need(a.n_vars>=2000 and a.n_obs>=1000,'Insufficient RNA for frozen model settings')
        a.write_h5ad(tmp/'model_input_raw.h5ad',compression='gzip'); sparse.save_npz(tmp/'BASELINE_COUNTS.npz',X)
        baseline.to_csv(tmp/'BASELINE_METADATA_HOLDOUT.csv.gz',index=False); genes.to_csv(tmp/'GENES.csv',index=False)
        tab=pd.DataFrame(qct); tab.to_csv(tmp/'QC_SUMMARY.csv',index=False)
        clones=m[m.barcode_lineage.ne('')].groupby(['barcode_lineage','sample']).size().unstack(fill_value=0).reindex(columns=[x[1] for x in SAMPLES],fill_value=0)
        clones['baseline_n']=clones[['Naive1','Naive2','Naive3']].sum(axis=1)
        clones.to_csv(tmp/'LINEAGE_COUNTS.csv')
        report=dict(status='PREPARED_NOT_TRAINED',n_naive_cells=a.n_obs,n_RNA_features=a.n_vars,
            baseline_assigned_cells=int(baseline.barcode_lineage.ne('').sum()),baseline_lineages=int((clones.baseline_n>0).sum()),
            baseline_lineages_ge2=int((clones.baseline_n>=2).sum()),
            baseline_lineages_endpoint_detected=int(((clones.baseline_n>0)&(clones[ARMS].sum(axis=1)>0)).sum()),
            endpoint_assigned_cells={x:int(m.loc[m['sample'].eq(x),'barcode_lineage'].ne('').sum()) for x in ARMS},
            model_obs_columns=[],model_obsm_keys=[],Custom_in_model=False,author_assignment_exact_results_verified=False)
        dump(tmp/'PREPARE_REPORT.json',report); print(json.dumps(report,indent=2),flush=True)
        need(report['baseline_lineages_ge2']>=20,'Insufficient repeated baseline lineages; model not started')
        need(all(v>=50 for v in report['endpoint_assigned_cells'].values()),'Too few endpoint barcode assignments')
        finish(tmp,target,sig)
    except BaseException:
        print('[INCOMPLETE PREPARATION PRESERVED]',tmp,flush=True); raise


def core_hashes(root):
    repo=root/'scRareCell'; anchor=repo/'paper_figures/Figure7_spatial/runs/XeniumPrime5K_MouseBrain_XOA300/scRareCell_v4/seed_42/COMPLETED_MANIFEST.json'
    need(anchor.is_file(),'Missing prior frozen-core run manifest')
    original=load(anchor)['inputs']['core_sha256']; need(original,'Empty frozen-core signature')
    for name,h in original.items(): need(sha(name)==h,'Frozen core changed: '+name)
    return original

def model_command(root,work,target):
    p=[str(root/'scRareCell/run_rarecell.py'),'GSE279162_PRETREAT_s42','--data_path',str(work/'prepared/model_input_raw.h5ad'),
       '--save_dir',str(target/'model'),'--seed','42']
    for k,v in PARAM.items(): p+=['--'+k,str(v)]
    return p

class GuardStop(BaseException): pass

def child(root,work,target):
    import anndata as ad, scanpy as sc, torch
    import skmisc.loess
    need(torch.cuda.is_available(),'CUDA unavailable')
    verify(work/'prepared'); core_hashes(root)
    a=ad.read_h5ad(work/'prepared/model_input_raw.h5ad'); ids=a.obs_names.tolist(); n=a.n_obs
    need(not len(a.obs.columns) and not len(a.var.columns) and not a.obsm and not a.layers and a.raw is None,'Training-input leakage')
    active=[False]; selected=[None]; trace=[]; initial=[None]
    def stop(ok,msg):
        if not bool(ok): raise GuardStop(msg)
    original_hvg=sc.pp.highly_variable_genes
    def hvg(z,*args,**kw):
        if not active[0]: return original_hvg(z,*args,**kw)
        stop(z.obs_names.tolist()==ids,'Core changed cell IDs/order')
        vals=z.X.data if sparse.issparse(z.X) else np.asarray(z.X)
        stop(np.isfinite(vals).all() and (vals>=0).all() and (vals==np.floor(vals)).all(),'HVGs not selected on raw counts')
        stop(kw.get('flavor')=='seurat_v3' and kw.get('n_top_genes')==2000,'Unexpected core HVG settings')
        try: result=original_hvg(z,*args,**kw)
        except Exception as e: raise GuardStop('HVG failed; variance fallback prohibited: '+str(e)) from e
        genes=z.var_names[z.var.highly_variable.to_numpy(bool)].tolist()
        stop(len(genes)==2000,'Wrong HVG count')
        if selected[0] is None: selected[0]=genes
        stop(set(genes)==set(selected[0]),'Train/eval HVGs differ')
        return result
    sc.pp.highly_variable_genes=hvg
    norm=sc.pp.normalize_total
    def normalize(z,*args,**kw):
        if active[0]:
            stop(z.obs_names.tolist()==ids and selected[0] is not None and set(z.var_names)==set(selected[0]),'Core filtering changed input')
            stop(kw.get('target_sum')==1e4,'Unexpected normalization target')
        return norm(z,*args,**kw)
    sc.pp.normalize_total=normalize
    repo=root/'scRareCell'; sys.path.insert(0,str(repo)); module=importlib.import_module('data.sc_dataset')
    need(Path(module.__file__).resolve()==(repo/'data/sc_dataset.py').resolve(),'Wrong dataset module')
    init=module.ScDataset.__init__
    def checked(self,*args,**kw):
        active[0]=True
        try:
            init(self,*args,**kw); z=self.data.detach().cpu().numpy()
            stop(z.shape==(n,2000) and np.isfinite(z).all(),'Unexpected model tensor')
            t=self.targets.detach().cpu().numpy() if hasattr(self.targets,'detach') else np.asarray(self.targets)
            stop(len(np.unique(t))==1,'Training received biological labels')
            h=hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()
            if initial[0] is None: initial[0]=h
            stop(initial[0]==h,'Train/eval tensors differ'); trace.append(dict(n=n,features=2000,sha256=h))
        finally: active[0]=False
    module.ScDataset.__init__=checked
    os.chdir(repo); sys.argv=model_command(root,work,target)
    try:
        runpy.run_path(str(repo/'run_rarecell.py'),run_name='__main__')
    except SystemExit as e:
        if e.code not in (0,None): raise
    stop(len(trace)>0,'Dataset guards not used')
    pd.DataFrame({'feature_id':selected[0]}).to_csv(target/'HVG_IDS.csv',index=False)
    dump(target/'CORE_GUARDS.json',dict(completed=True,dataset_calls=trace,cell_order_checked=True,no_HVG_fallback=True))


def run_model(root,work):
    import torch
    import scanpy,anndata,skmisc.loess
    prep=work/'prepared'; verify(prep); core=core_hashes(root)
    target=work/'runs/seed_42'; target.parent.mkdir(exist_ok=True)
    sig=dict(prepared=sha(prep/'MANIFEST.json'),script=sha(__file__),core=core,parameters=PARAM,seed=42)
    if reuse(target,sig): return
    need(torch.cuda.is_available(),'No visible GPU. Use your allocated GPU shell; do not override scheduler CUDA_VISIBLE_DEVICES.')
    stage=Path(tempfile.mkdtemp(prefix='seed42_running_',dir=target.parent))
    dump(stage/'COMMAND.json',model_command(root,work,stage)); dump(stage/'RUN_INPUT.json',sig)
    try:
        print('[TRAIN] Frozen scRareCell; seed42; GPU',torch.cuda.get_device_name(0),flush=True)
        print('[LOG]',stage/'console.log',flush=True)
        env=os.environ.copy(); env.update(PYTHONHASHSEED='42',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
        with (stage/'console.log').open('w') as log:
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--root',str(root),'--stage','child','--target',str(stage)],
                           stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
        need(load(stage/'CORE_GUARDS.json')['completed'],'Core guards failed')
        rs=list((stage/'model').rglob('result.csv')); need(len(rs)==1,'Expected exactly one result.csv')
        p=pd.read_csv(rs[0],dtype=str,keep_default_na=False)
        m=pd.read_csv(prep/'BASELINE_METADATA_HOLDOUT.csv.gz',dtype=str,keep_default_na=False)
        need({'cell_id_obs','predicted_cluster','is_rare_pred'}.issubset(p),'Unexpected model result schema')
        need(p.cell_id_obs.is_unique and p.cell_id_obs.tolist()==m.model_id.tolist(),'Model output IDs/order differ')
        y=pd.to_numeric(p.predicted_cluster).to_numpy(float)
        need(np.isfinite(y).all() and (y==np.floor(y)).all(),'Noninteger clusters')
        flags=p.is_rare_pred.str.lower(); need(flags.isin(['0','1','0.0','1.0','true','false']).all(),'Bad rare calls')
        pd.DataFrame(dict(model_id=p.cell_id_obs,cluster=y.astype(int),is_rare_pred=flags.isin(['1','1.0','true']))).to_csv(stage/'PREDICTIONS.csv',index=False)
        core_hashes(root); need(sha(prep/'MANIFEST.json')==sig['prepared'],'Input changed')
        finish(stage,target,sig)
    except BaseException:
        print('[FAILED RUN PRESERVED]',stage,'; inspect console.log',flush=True); raise
    print('[MODEL COMPLETE]',target,flush=True)


def report(work):
    from sklearn.decomposition import PCA
    prep=work/'prepared'; run=work/'runs/seed_42'; verify(prep); verify(run)
    sig=dict(prepared=sha(prep/'MANIFEST.json'),run=sha(run/'MANIFEST.json'),script=sha(__file__),policy=POLICY)
    target=work/'report'
    if reuse(target,sig): return
    tmp=Path(tempfile.mkdtemp(prefix='report_',dir=work))
    try:
        pred=pd.read_csv(run/'PREDICTIONS.csv',dtype={'model_id':str}); pred['is_rare_pred']=pred.is_rare_pred.astype(str).str.lower().isin(['true','1'])
        summary=pred.groupby('cluster').agg(n_cells=('model_id','size'),T5_rare=('is_rare_pred','sum'))
        summary['fraction']=summary.n_cells/len(pred); summary['rare_call_fraction']=summary.T5_rare/summary.n_cells
        summary['small_candidate']=(summary.n_cells>=20)&(summary.fraction<.05)&(summary.rare_call_fraction>=.5)
        # Freeze prediction-only candidates before opening the fate/clone table.
        summary.to_csv(tmp/'ALL_CLUSTER_SUMMARY.csv')
        dump(tmp/'CANDIDATE_FREEZE.json',dict(rule=POLICY['candidate'],clusters=summary.index[summary.small_candidate].astype(int).tolist()))
        m=pd.read_csv(prep/'BASELINE_METADATA_HOLDOUT.csv.gz',dtype={'model_id':str,'barcode_lineage':str},keep_default_na=False)
        need(m.model_id.tolist()==pred.model_id.tolist(),'Baseline IDs changed')
        m=m.merge(pred,on='model_id',validate='one_to_one')
        counts=pd.read_csv(prep/'LINEAGE_COUNTS.csv',dtype={'barcode_lineage':str}).set_index('barcode_lineage')
        assigned=m[m.barcode_lineage.ne('')]; ct=pd.crosstab(assigned.barcode_lineage,assigned.cluster).reindex(columns=summary.index,fill_value=0)
        need(np.array_equal(ct.sum(1),counts.loc[ct.index,'baseline_n']),'Baseline lineage counts disagree')
        state=ct.idxmax(axis=1).astype(int); purity=ct.max(1)/ct.sum(1); eligible=(ct.sum(1)>=2)&(purity>=.8)
        clone=counts.loc[ct.index].copy(); clone['state']=state; clone['purity']=purity; clone['eligible']=eligible
        clone['detected_arms']=(clone[ARMS]>0).sum(axis=1); clone.to_csv(tmp/'ALL_BASELINE_LINEAGES.csv')
        library_counts=pd.crosstab(m.cluster,m['sample'])
        library_counts.to_csv(tmp/'BASELINE_LIBRARY_COMPOSITION.csv')
        summary['max_library_fraction']=library_counts.max(axis=1)/library_counts.sum(axis=1)
        coverage=assigned.groupby('cluster').agg(assigned_cells=('model_id','size'),distinct_lineages=('barcode_lineage','nunique'))
        summary=summary.join(coverage).fillna({'assigned_cells':0,'distinct_lineages':0})
        summary['eligible_lineages']=clone[eligible].groupby('state').size().reindex(summary.index,fill_value=0)
        summary.to_csv(tmp/'ALL_CLUSTER_SUMMARY.csv')
        need(eligible.sum()>=10,'Insufficient eligible baseline lineages; cannot produce fate figure')
        use=clone[eligible]; observed=(use[ARMS]>0)
        rates=observed.groupby(use.state).mean().reindex(summary.index)
        rates.to_csv(tmp/'ENDPOINT_DETECTION_FRACTIONS.csv')
        sizes=pd.cut(use.baseline_n,[1,2,4,9,np.inf],labels=['2','3-4','5-9','>=10'])
        strat=[]
        for (s,b),part in use.groupby([use.state,sizes],observed=True):
            for arm in ARMS: strat.append(dict(state=int(s),baseline_bin=str(b),arm=arm,n_lineages=len(part),endpoint_detected=int((part[arm]>0).sum())))
        pd.DataFrame(strat).to_csv(tmp/'BASELINE_ABUNDANCE_STRATIFIED_DETECTION.csv',index=False)
        spectrum=pd.crosstab(use.state,use.detected_arms).reindex(index=summary.index,columns=range(7),fill_value=0)
        spectrum.to_csv(tmp/'NUMBER_OF_ARMS_DETECTED_COUNTS.csv')
        X=sparse.load_npz(prep/'BASELINE_COUNTS.npz'); genes=pd.read_csv(prep/'GENES.csv',dtype=str)
        total=np.asarray(X.sum(1)).ravel(); Y=X.astype(float).multiply((1e4/total)[:,None]).tocsr(); Y.data=np.log1p(Y.data)
        selected=pd.read_csv(run/'HVG_IDS.csv',dtype=str).feature_id; cols=pd.Index(genes.feature_id).get_indexer(selected)
        need((cols>=0).all(),'HVG IDs not found'); Z=Y[:,cols].toarray(); std=Z.std(0); Z=(Z-Z.mean(0))/np.maximum(std,1e-8)
        coords=PCA(n_components=2,svd_solver='randomized',random_state=42).fit_transform(Z)
        pd.DataFrame(dict(model_id=m.model_id,PC1=coords[:,0],PC2=coords[:,1])).to_csv(tmp/'RNA_PCA.csv',index=False)
        markerdata={}; inventory=[]
        for gene in MARKERS:
            jj=np.flatnonzero(genes.symbol.eq(gene))
            inventory.append(dict(gene=gene,n_feature_ids=len(jj),status='MEASURED_UNIQUE' if len(jj)==1 else 'ABSENT_OR_AMBIGUOUS_NOT_PLOTTED'))
            if len(jj)==1: markerdata[gene]=Y[:,jj[0]].toarray().ravel()
        pd.DataFrame(inventory).to_csv(tmp/'MARKER_INVENTORY.csv',index=False)
        need(len(markerdata)>=6,'Too few predefined measured markers')
        expression=pd.DataFrame(markerdata,index=m.index); expression['cluster']=m.cluster
        means=expression.groupby('cluster').mean(); detection=(pd.DataFrame(markerdata)>0).groupby(m.cluster).mean()
        means.to_csv(tmp/'MARKER_MEANS.csv'); detection.to_csv(tmp/'MARKER_DETECTION.csv')
        shown=[]
        for s,part in use.groupby('state'):
            chosen=part.assign(key=part.index).sort_values(['baseline_n','key'],ascending=[False,True]).head(8)
            shown.extend(chosen.index)
        pd.Series(shown,name='barcode_lineage').to_csv(tmp/'DISPLAYED_LINEAGES.csv',index=False)
        supported=summary.index[summary.small_candidate&(summary.eligible_lineages>=5)].tolist()
        status=dict(status='EXPLORATORY_CASE_READY_FOR_REVIEW' if supported else 'DIAGNOSTIC_ONLY_NO_SUPPORTED_SMALL_STATE',
            n_baseline=len(m),n_assigned_cells=len(assigned),n_baseline_lineages=len(clone),n_eligible_lineages=len(use),
            small_candidates=summary.index[summary.small_candidate].tolist(),small_states_ge5_eligible_lineages=supported,
            endpoint='Observed descendants, not survival or death labels',outcome_association_success_claimed=False)
        dump(tmp/'CASE_ASSESSMENT.json',status)
        draw(tmp,summary,m,coords,means,detection,use,rates,spectrum,counts,shown,status)
        text=json.dumps(status,indent=2)+'\n\n'+summary.to_string()+'\n\n'+POLICY['endpoint']+'\n'
        (tmp/'READBACK.txt').write_text(text); print(text)
        dump(tmp/'PROTOCOL.json',sig); shutil.copy2(__file__,tmp/'render_and_analysis_source.py')
        finish(tmp,target,sig)
    except BaseException:
        print('[INCOMPLETE REPORT PRESERVED]',tmp); raise
    print('[FIGURE]',target/'Figure8_clonal_v1.png',flush=True)


def draw(out,summary,m,coords,means,det,clone,rates,spectrum,allcounts,shown,status):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':6,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(7.09,8.66),facecolor='white')
    cm=colors.LinearSegmentedColormap.from_list('seq',['#F4F8F7','#91CFD0','#176B8E'])
    states=summary.index.tolist(); colours={c:plt.get_cmap('tab20')(i%20) for i,c in enumerate(states)}
    def ax(x,y,w,h): return fig.add_axes([x/180,1-(y+h)/220,w/180,h/220])
    def title(x,y,letter,text):
        fig.text(x/180,1-y/220,letter,fontsize=9,weight='bold',va='top')
        fig.text((x+5)/180,1-y/220,text,fontsize=7,va='top',color='#233C49')
    def clean(a):
        for k in ['top','right']: a.spines[k].set_visible(False)
        a.tick_params(length=2,labelsize=5.2,pad=1)
    title(3,3,'a','Pre-exposure RNA → observed clonal outcomes')
    a=ax(7,10,166,14); a.axis('off')
    a.text(.01,.65,f'Untreated\n{len(m):,} cells',ha='left',va='center',fontsize=7)
    a.annotate('',xy=(.30,.65),xytext=(.16,.65),arrowprops={'arrowstyle':'->','lw':1})
    a.text(.31,.65,f'{len(clone):,} eligible\nbarcode lineages',ha='left',va='center',fontsize=7)
    a.annotate('',xy=(.58,.65),xytext=(.50,.65),arrowprops={'arrowstyle':'->','lw':1})
    a.text(.60,.65,'Six parallel exposures\nendpoint scRNA-seq',fontsize=7,va='center')
    a.text(.01,.01,'No endpoint detection ≠ cell death. One cell line; original study reanalysis.',fontsize=5.5)
    title(3,30,'b','Pretreatment RNA landscape')
    a=ax(9,39,65,49)
    for c in states:
        mask=m.cluster.eq(c).to_numpy(); a.scatter(coords[mask,0],coords[mask,1],s=.8,c=[colours[c]],lw=0,rasterized=True)
        centre=np.median(coords[mask],axis=0); a.text(*centre,'C'+str(c),fontsize=5.5)
    a.set_xlabel('RNA PC1',fontsize=6); a.set_ylabel('RNA PC2',fontsize=6); clean(a)
    title(89,30,'c','Pretreatment markers')
    a=ax(101,39,68,48)
    vv=means.reindex(states); dd=det.reindex(states); lo=vv.to_numpy().min(0); hi=vv.to_numpy().max(0)
    scaled=(vv-lo)/np.where(hi>lo,hi-lo,1.)
    yy,xx=np.indices(vv.shape); a.scatter(xx.ravel(),yy.ravel(),s=(22*dd.to_numpy()).ravel(),c=scaled.to_numpy().ravel(),cmap=cm,vmin=0,vmax=1,lw=0)
    a.set_xticks(range(len(vv.columns))); a.set_xticklabels(vv.columns,rotation=60,ha='right',fontsize=5.2)
    a.set_yticks(range(len(states))); a.set_yticklabels(['C'+str(c) for c in states],fontsize=5.2); a.set_ylim(len(states)-.5,-.5); a.tick_params(length=0)
    cb=ax(172,42,1.3,30); fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,1),cmap=cm),cax=cb,ticks=[0,1]); cb.set_title('Rel.',fontsize=5)
    title(3,103,'d','Barcode-lineage endpoint detection')
    a=ax(16,113,67,34); v=rates.reindex(states).to_numpy(); custom=cm.copy(); custom.set_bad('#DADADA')
    a.imshow(np.ma.masked_invalid(v),cmap=custom,vmin=0,vmax=1,aspect='auto',interpolation='nearest')
    a.set_xticks(range(6)); a.set_xticklabels(ARMS,rotation=40,ha='right',fontsize=5.3)
    a.set_yticks(range(len(states))); a.set_yticklabels([f'C{c} (n={int(summary.loc[c,"eligible_lineages"])})' for c in states],fontsize=5)
    a.tick_params(length=0)
    ca=ax(86,114,1.2,30); fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,1),cmap=cm),cax=ca,ticks=[0,.5,1]); ca.tick_params(labelsize=5,pad=1); ca.set_title('Frac.',fontsize=5)
    title(95,103,'e','Number of arms with observed descendants')
    a=ax(106,113,65,34); denom=spectrum.sum(axis=1).replace(0,np.nan); values=spectrum.div(denom,axis=0); bottom=np.zeros(len(states))
    for k in range(7):
        val=values[k].fillna(0).to_numpy(); a.barh(np.arange(len(states)),val,left=bottom,height=.8,color=plt.get_cmap('viridis')(k/6),label=str(k)); bottom+=val
    for row,c in enumerate(states):
        if int(summary.loc[c,'eligible_lineages'])==0: a.barh(row,1,height=.8,color='#DADADA',hatch='//')
    a.invert_yaxis(); a.set_yticks(range(len(states))); a.set_yticklabels(['C'+str(c) for c in states],fontsize=5); a.set_xlim(0,1); clean(a)
    a.legend(ncol=7,fontsize=4.6,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.18),handlelength=.8,columnspacing=.5)
    title(3,168,'f','Baseline-selected lineage examples | not a survival heatmap')
    if shown:
        t=clone.loc[shown]; late=t[ARMS].to_numpy(float)
        total=allcounts[ARMS].sum(0).to_numpy(float); z=np.log1p(late*1e4/np.maximum(total,1))
        a=ax(17,179,145,29); a.imshow(z.T,cmap=cm,aspect='auto',interpolation='nearest',vmin=0,vmax=max(float(z.max()),.01))
        a.set_yticks(range(6)); a.set_yticklabels(ARMS,fontsize=5.3); a.set_xticks([]); a.tick_params(length=0)
        strip=ax(17,175,145,2); strip.imshow(np.array([colours[int(c)][:3] for c in t.state])[None,:,:],aspect='auto'); strip.axis('off')
        for s in sorted(set(t.state)):
            ix=np.flatnonzero(t.state.eq(s)); fig.text((17+145*(float(ix.mean())+.5)/len(t))/180,1-174/220,f'C{s}',ha='center',va='bottom',fontsize=5)
        c=ax(166,181,1.5,25); fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,max(float(z.max()),.01)),cmap=cm),cax=c); c.tick_params(labelsize=5)
    fig.text(.05,.015,'Endpoints: log1p(cells per 10,000 assigned endpoint cells). Grey: no eligible baseline lineages. No p-values.',fontsize=5.2)
    for ext in ['png','pdf','svg']: fig.savefig(out/f'Figure8_clonal_v1.{ext}',dpi=400,facecolor='white')
    plt.close(fig)
    (out/'FIGURE_LEGEND.txt').write_text('Figure8 exploratory GSE279162 case. '+json.dumps(POLICY,ensure_ascii=False,indent=2)+
      '\nRNA PC coordinates are calculated from label-blind baseline RNA using saved HVG identities, not assumed fused-embedding row order. '
      'Dots: per-cluster mean RNA on per-gene relative scale; area: detection fraction. '
      'Lineage states require >=2 baseline cells and >=80% purity. All groups shown; no endpoint-driven selection. '
      'Panels d/e use equal weights per eligible lineage, with shared-clone dependence across arms. '
      'Panel f displays <=8 lineages per state, ranked by BASELINE cell count; full data supplied. '
      'Zero means not detected, not dead. Library-size adjustment is not absolute lineage growth or a treatment effect. '
      'Barcode assignment is a Python reconstruction of released author rules; no author-result identity claim.\n')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--stage',choices=['prepare','finish','all','child'],default='prepare'); p.add_argument('--target',type=Path)
    args=p.parse_args(); root=args.root.resolve(); work=root/'scRareCell/paper_figures/Figure8_clonal_fate/GSE279162_v1'
    work.mkdir(parents=True,exist_ok=True)
    if args.stage=='child': child(root,work,args.target.resolve()); return
    with (work/'.LOCK').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage in ['prepare','all']: prepare(root,work)
        if args.stage in ['finish','all']: run_model(root,work); report(work)
    print('[DONE]',work)

if __name__=='__main__':
    try: main()
    except BaseException as e:
        if isinstance(e,SystemExit): raise
        print('[STOP]',type(e).__name__+': '+str(e),file=sys.stderr,flush=True); traceback.print_exc(); sys.exit(1)
