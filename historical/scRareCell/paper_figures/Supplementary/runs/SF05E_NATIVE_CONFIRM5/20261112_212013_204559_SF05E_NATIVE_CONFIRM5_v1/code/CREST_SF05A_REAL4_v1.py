#!/usr/bin/env python3
"""Paired REAL4 magnitude-pruning ablation. Frozen inputs/code are never edited."""
import argparse, csv, fcntl, hashlib, json, math, os, re, shlex, shutil
import subprocess, sys, traceback
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (matthews_corrcoef, cohen_kappa_score,
    normalized_mutual_info_score, adjusted_rand_score)

TZ = timezone(timedelta(hours=8))
VERSION = 'SF05A_REAL4_v1'
# dataset, display, expected cell count, expected rare reference groups
DATASETS = [('GSE103354','Airway',7193,4), ('GSE119531','UUO kidney',6147,9),
            ('GSE139658','iLNs',9662,17), ('GSE84133','Pancreas',8569,9)]
SOURCE = ['run_rarecell.py','ConMix.py','prune/prune_simCLR.py',
          'prune/mask.py','models/sc_encoder.py','data/sc_dataset.py','utils.py']
PARAMS = dict(phase1_epochs=30, phase2_epochs=30, batch_size=256, lr=0.2,
              tag_num=50, temperature=0.5, z_dim=128, random_prune_percent=0,
              num_workers=0, n_hvg=2000, n_gini=0, mask_prob=0.3,
              rare_threshold=0.05, print_freq=20, save_freq=999)
METRICS = ['F1','Precision','Recall','MCC','Kappa','G_mean','NMI','ARI','BPMS',
           'matched_Dice','cardinality_factor','FPR']

def need(ok, msg):
    if not ok: raise RuntimeError('[STOP] ' + msg)
def now(): return datetime.now(TZ).isoformat(timespec='seconds')
def stamp(): return datetime.now(TZ).strftime('%Y%m%d_%H%M%S_%f')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()
def dump(path,obj):
    path=Path(path); temp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)
def load(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def read(path): return pd.read_csv(path,dtype=str,keep_default_na=False)
def check_hashes(items):
    for p,h in items.items(): need(Path(p).is_file() and sha(p)==h,'Input changed: '+p)
def bits(s):
    x=s.astype(str).str.strip().str.lower().map({'0':0,'1':1,'0.0':0,'1.0':1,'true':1,'false':0})
    need(x.notna().all(),'Nonbinary flags'); return x.to_numpy(np.int8)
def sup(root): return root/'scRareCell/paper_figures/Supplementary'
def pointer(root):
    suffix = '_AUDITED' if os.environ.get('CREST_SF05_AUDITED_BASELINE') == '1' else ''
    return sup(root) / 'registry' / f'SF05A_REAL4{suffix}_LATEST_CANDIDATE.json'
def resolve(root,run):
    if run: return Path(run).resolve()
    need(pointer(root).is_file(),'No REAL4 run found')
    return Path(load(pointer(root))['path'])
def truth_check(t,n,k):
    need({'cell_id','cell_id_alt','true_label','is_rare'} <= set(t),'Truth columns missing')
    need(len(t)==n and t.cell_id.is_unique and not t.cell_id.str.strip().eq('').any(),'Truth IDs/count')
    need(not t.true_label.str.strip().str.lower().isin(['','unknown','miss','nan','unassigned']).any(),
         'Selected dataset contains unassigned labels')
    y=bits(t.is_rare); g=pd.DataFrame({'label':t.true_label,'y':y}).groupby('label').y
    need((g.nunique()==1).all() and int(g.first().sum())==k,'Rare-group scope changed')
    need(0<int(y.sum())<n,'Both reference classes required')
    return y

def aligned(t,p):
    need(len(t)==len(p),'Incomplete cell coverage')
    choices=[]
    for a in ['cell_id','cell_id_alt']:
        ids=pd.Index(t[a].str.strip())
        if ids.has_duplicates or (ids=='').any(): continue
        for b in ['cell_id','cell_id_obs']:
            if b not in p: continue
            q=pd.Index(p[b].str.strip())
            if q.has_duplicates or (q=='').any(): continue
            ix=ids.get_indexer(q)
            if (ix>=0).all() and len(np.unique(ix))==len(t): choices.append((a+' <- '+b,ix))
    need(bool(choices),'No exact complete ID mapping; no positional fallback')
    need(all(np.array_equal(choices[0][1],x[1]) for x in choices),'Conflicting ID mappings')
    return p.iloc[np.argsort(choices[0][1])].reset_index(drop=True),choices[0][0]

def plan(root,seeds,mode,concurrency):
    import ast, h5py
    reg=sup(root)/'registry'; reg.mkdir(parents=True,exist_ok=True)
    with (reg/'.SF05A_REAL4.lock').open('a+') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if pointer(root).exists():
            old=Path(load(pointer(root))['path'])
            raise RuntimeError('REAL4 already staged: '+str(old)+'; use status/collect, do not resubmit')
        if mode=='submit': need(shutil.which('sbatch') is not None,'sbatch unavailable')
        else:
            need(bool(os.getenv('SLURM_JOB_ID')),'Local training requires an allocated GPU shell')
            import torch
            need(torch.cuda.is_available(),'No CUDA device in allocated shell')
        need(len(seeds)==len(set(seeds)) and len(seeds)>0 and min(seeds)>=0,'Invalid seed list')
        core=root/'scRareCell'
        locks={str(core/p):sha(core/p) for p in SOURCE}
        pilot=sup(root)/'runs/SF05/20261103_183808_604489_SF05A_pruning_pilot_v1/SOURCE_LOCKS.json'
        need(pilot.is_file(),'Original pilot source lock missing')
        oldlocks=load(pilot)
        need(all(oldlocks.get(p)==h for p,h in locks.items()),'Code differs from validated pilot')
        tree=ast.parse((core/'run_rarecell.py').read_text())
        flags={a.value for node in ast.walk(tree) if isinstance(node,ast.Call)
               and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument'
               for a in node.args if isinstance(a,ast.Constant) and isinstance(a.value,str)}
        need(all('--'+f in flags for f in list(PARAMS)+['seed','prune_percent','data_path','save_dir']),
             'Frozen entrypoint does not expose the required options')
        final20=root/'scRareCell/project_audit/config/final20_datasets.txt'
        members=[s.split('#')[0].strip() for s in final20.read_text().splitlines()]
        source_lock_path=sup(root)/'runs/SF02/20261103_032432_601357_SF02_v2_alltypes/INPUT_SHA256.json'
        sf02=load(source_lock_path)
        records=[]; input_hash={str(final20):sha(final20),str(pilot):sha(pilot),str(source_lock_path):sha(source_lock_path)}
        for ds,name,n,k in DATASETS:
            need(ds in members,'Not in FINAL20: '+ds)
            base=root/'data/real_benchmark'/ds
            data=base/(ds+'.h5ad'); truth=base/(ds+'_labels_full.csv')
            input_hash[str(data)]=sha(data); input_hash[str(truth)]=sha(truth)
            need(sf02.get(str(truth),{}).get('sha256')==input_hash[str(truth)],'Truth changed since SF02: '+ds)
            t=read(truth); truth_check(t,n,k)
            with h5py.File(data,'r') as f:
                obs=f['obs']; key=obs.attrs.get('_index','_index')
                if isinstance(key,bytes): key=key.decode()
                names=[x.decode() if isinstance(x,bytes) else str(x) for x in obs[key][...]]
            need(len(names)==n and len(set(names))==n,'H5AD cell IDs/count: '+ds)
            need(any(set(names)==set(t[c]) for c in ['cell_id','cell_id_alt']),
                 'H5AD/reference ID sets differ: '+ds)
            records.append(dict(dataset=ds,display=name,n_cells=n,n_rare_types=k,
                                data_path=str(data),truth_path=str(truth)))
        run=sup(root)/'runs/SF05_REAL'/(stamp()+'_'+VERSION)
        run.mkdir(parents=True,exist_ok=False)
        for f in ['tasks','logs','inputs','source_code','evaluations']: (run/f).mkdir()
        shutil.copy2(Path(__file__).resolve(),run/'SCRIPT_USED.py')
        mask_adapter = run / 'CREST_SF05B_masks.py'
        shutil.copy2(Path(__file__).resolve().with_name(mask_adapter.name), mask_adapter)
        for p in SOURCE:
            target=run/'source_code'/p; target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(core/p,target)
        for r in records: shutil.copy2(r['truth_path'],run/'inputs'/Path(r['truth_path']).name)
        tasks=[]
        for rec in records:
            for seed in seeds:
                for arm,prune in [('FULL',0.75),('NO_PRUNING',0.0)]:
                    tid=f"{rec['dataset']}_{arm}_seed{seed}"; folder=run/'tasks'/tid; folder.mkdir()
                    cmd=[str(root/'rarecell_env/bin/python'),'-u','run_rarecell.py',VERSION+'_'+tid,
                         '--data_path',rec['data_path'],'--save_dir',str(folder/'model_output'),
                         '--seed',str(seed),'--prune_percent',str(prune)]
                    for f,v in PARAMS.items(): cmd+=['--'+f,str(v)]
                    tasks.append(dict(index=len(tasks),task_id=tid,**rec,arm=arm,seed=seed,prune_percent=prune,command=cmd))
        dump(run/'TASKS.json',tasks)
        pd.DataFrame([{**r,'command':shlex.join(r['command'])} for r in tasks]).to_csv(run/'RUN_MATRIX.csv',index=False)
        m=dict(version=VERSION,created_beijing=now(),root=str(root),state='STAGED',seeds=seeds,
               datasets=records,parameters=PARAMS,task_count=len(tasks),code_sha256=locks,
               input_sha256=input_hash,script_sha256=sha(run/'SCRIPT_USED.py'),tasks_sha256=sha(run/'TASKS.json'),
               mask_adapter_sha256=sha(mask_adapter),
               statistical_unit='Dataset; seeds are computational repeats, not independent biological samples')
        dump(run/'MANIFEST.json',m)
        dump(pointer(root),dict(path=str(run),version=VERSION,created_beijing=now(),state='STAGED'))
        check_hashes(locks); check_hashes(input_hash)
        print('RUN:',run,flush=True)
        print('DESIGN:',len(records),'datasets x',len(seeds),'seeds x 2 arms =',len(tasks),'tasks',flush=True)
        if mode=='submit':
            job=run/'train.sbatch'
            job.write_text('#!/bin/bash\n#SBATCH --job-name=SF05A_REAL4\n#SBATCH --partition=a100\n'
                '#SBATCH --qos=a100g2\n#SBATCH --gres=gpu:1\n#SBATCH --cpus-per-task=4\n'
                '#SBATCH --mem=32G\n#SBATCH --time=04:00:00\n'
                +f'#SBATCH --output={run}/logs/%A_%a.out\n#SBATCH --error={run}/logs/%A_%a.err\n'
                +'set -Eeuo pipefail\nexport PYTHONDONTWRITEBYTECODE=1\n'
                +'export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4\n'
                +'exec '+shlex.quote(sys.executable)+' -u '+shlex.quote(str(run/'SCRIPT_USED.py'))
                +' worker --root '+shlex.quote(str(root))+' --run '+shlex.quote(str(run))
                +' --index "$SLURM_ARRAY_TASK_ID"\n',encoding='utf-8')
            result=subprocess.run(['sbatch','--parsable',f'--array=0-{len(tasks)-1}%{concurrency}',str(job)],
                                  capture_output=True,text=True)
            m.update(submit_stdout=result.stdout,submit_stderr=result.stderr)
            if result.returncode:
                m['state']='SUBMISSION_FAILED'; dump(run/'MANIFEST.json',m)
                raise RuntimeError('Submission failed; plan preserved at '+str(run)+': '+result.stderr)
            jobid=result.stdout.strip().split(';')[0]
            m.update(state='SUBMITTED',job_id=jobid,submitted_beijing=now()); dump(run/'MANIFEST.json',m)
            need(jobid.isdigit(),'Unexpected sbatch response; inspect manifest, do not blindly resubmit')
            print('[SUBMITTED] ARRAY:',jobid,'MAX SIMULTANEOUS GPU TASKS:',concurrency,flush=True)
        else:
            m['state']='LOCAL_RUNNING'; dump(run/'MANIFEST.json',m)
    if mode=='local':
        for i in range(len(tasks)): worker(root,run,i)
    print('STATUS / RESULTS: python',run/'SCRIPT_USED.py','status --root',root,'--run',run)
    return run

def evaluate_task(task,path,folder):
    t=read(task['truth_path']); y=truth_check(t,task['n_cells'],task['n_rare_types'])
    raw=read(path)
    need({'is_rare_pred','predicted_label'} <= set(raw),'Prediction fields missing')
    p,mapping=aligned(t,raw); z=bits(p.is_rare_pred)
    labels=p.predicted_label.str.strip().to_numpy()
    need(not np.isin(labels,['','-1','-1.0','nan','None']).any(),'Missing predicted partition')
    truth=t.true_label.to_numpy()
    tp=int(((y==1)&(z==1)).sum()); fp=int(((y==0)&(z==1)).sum())
    fn=int(((y==1)&(z==0)).sum()); tn=int(((y==0)&(z==0)).sum())
    ct=pd.crosstab(pd.Series(truth),pd.Series(labels)).to_numpy(float)
    need(ct.sum()==len(t),'Incomplete contingency')
    dice=2*ct/(ct.sum(1)[:,None]+ct.sum(0)[None,:])
    a,b=linear_sum_assignment(-dice); nt,nc=ct.shape
    matched=float(dice[a,b].mean()); card=min(nt,nc)/max(nt,nc)
    recall=tp/(tp+fn); precision=tp/(tp+fp) if tp+fp else 0.0
    metric=dict(task_id=task['task_id'],dataset=task['dataset'],display=task['display'],
                seed=task['seed'],arm=task['arm'],TP=tp,FP=fp,FN=fn,TN=tn,
                n_cells=len(t),
                F1=2*tp/(2*tp+fp+fn),Precision=precision,Recall=recall,FPR=fp/(tn+fp),
                MCC=float(matthews_corrcoef(y,z)),Kappa=float(cohen_kappa_score(y,z)),
                G_mean=math.sqrt(recall*tn/(tn+fp)),
                NMI=float(normalized_mutual_info_score(truth,labels,average_method='arithmetic')),
                ARI=float(adjusted_rand_score(truth,labels)),BPMS=matched*card,
                matched_Dice=matched,cardinality_factor=card,mapping=mapping)
    need(all(np.isfinite(metric[k]) for k in METRICS),'Nonfinite metric')
    audits=[]
    internal=load(path.parent/'metrics.json')
    values={re.sub('[^a-z0-9]','',k.lower()):v for k,v in internal.items()}
    for k in ['F1','Precision','Recall','MCC','Kappa','G_mean','NMI','ARI']:
        old=values.get(re.sub('[^a-z0-9]','',k.lower()))
        if isinstance(old,(int,float)):
            audits.append(dict(metric=k,internal=old,recomputed=metric[k],difference=metric[k]-old))
    pd.DataFrame(audits,columns=['metric','internal','recomputed','difference']).to_csv(
        folder/'INTERNAL_METRIC_CHECK.csv',index=False)
    need(all(np.isfinite(x['difference']) and abs(x['difference'])<=5e-5 for x in audits),
         'Internal metrics differ from exact-ID evaluation; see INTERNAL_METRIC_CHECK.csv')
    for name in ['embeddings_cl.npy','embeddings_fused.npy']:
        array=np.load(path.parent/name,mmap_mode='r',allow_pickle=False)
        need(array.ndim==2 and len(array)==len(t) and np.isfinite(array).all(),'Invalid '+name)
    # Do not assume that .npy row order is the reference-table order.
    for name in ['is_rare_pred.npy','predictions.npy']:
        array=np.load(path.parent/name,mmap_mode='r',allow_pickle=False)
        need(array.shape==(len(t),),'Invalid '+name)
    per=[]
    for name,ix in t.groupby('true_label',sort=False).indices.items():
        per.append(dict(dataset=task['dataset'],seed=task['seed'],arm=task['arm'],
                        reference_type=name,is_rare_reference=int(y[ix[0]]),n_cells=len(ix),
                        n_called_rare=int(z[ix].sum()),fraction_called_rare=float(z[ix].mean())))
    pd.DataFrame(per).to_csv(folder/'PER_TYPE.csv',index=False)
    pd.DataFrame([metric]).to_csv(folder/'METRICS.csv',index=False,float_format='%.12g')
    return metric

def worker(root,run,index):
    m=load(run/'MANIFEST.json')
    need(m['root']==str(root) and sha(run/'SCRIPT_USED.py')==m['script_sha256'],'Run/script identity')
    need(sha(run/'TASKS.json')==m['tasks_sha256'],'Task definitions changed')
    tasks=load(run/'TASKS.json'); need(0<=index<len(tasks),'Invalid array index'); task=tasks[index]
    folder=run/'tasks'/task['task_id']
    with (folder/'ATTEMPT.lock').open('x') as f: f.write(now()+'\n')
    status=folder/'STATUS.json'; dump(status,dict(state='RUNNING',time_beijing=now()))
    try:
        check_hashes(m['code_sha256'])
        selected={p:m['input_sha256'][p] for p in [task['data_path'],task['truth_path']]}
        check_hashes(selected)
        need(not (folder/'model_output').exists(),'Existing training output; no overwrite')
        (folder/'COMMAND.txt').write_text(shlex.join(task['command'])+'\n',encoding='utf-8')
        env=os.environ.copy(); env.update(PYTHONDONTWRITEBYTECODE='1',MKL_NUM_THREADS='1',
                                           OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
        mask_adapter = run / 'CREST_SF05B_masks.py'
        need(sha(mask_adapter) == m['mask_adapter_sha256'], 'Mask adapter changed')
        mask_audit = folder / 'MASK_AUDIT.json'
        inference_rng = folder / 'INFERENCE_RNG.json'
        original = task['command']
        need(original[2] == 'run_rarecell.py', 'Unexpected REAL4 frozen command')
        audited = original[:2] + [str(mask_adapter), '--core', str(root/'scRareCell'),
                                  '--audit', str(mask_audit), '--arm', task['arm'],
                                  '--'] + original[3:]
        (folder/'AUDITED_COMMAND.txt').write_text(shlex.join(audited)+'\n',encoding='utf-8')
        with (folder/'run.log').open('w',encoding='utf-8') as log:
            result=subprocess.run(audited,cwd=root/'scRareCell',env=env,
                                  stdout=log,stderr=subprocess.STDOUT)
        need(result.returncode==0,'Training exit '+str(result.returncode)+'; see run.log')
        need(load(mask_audit)['state'] == 'PASS', 'Missing passed forward-mask audit')
        need(set(load(inference_rng)) == {'C5', 'T5'}, 'Incomplete C5/T5 random state')
        predictions=list((folder/'model_output').glob('*/result.csv'))
        need(len(predictions)==1,'Expected one result.csv'); path=predictions[0]
        for f in ['phase1.pt','phase2.pt','metrics.json','runtime_log.json']:
            need((path.parent/f).is_file(),'Missing '+f)
        output_hashes={str(p):sha(p) for p in path.parent.iterdir() if p.is_file()}
        metric=evaluate_task(task,path,folder)
        check_hashes(selected); check_hashes(m['code_sha256']); check_hashes(output_hashes)
        dump(status,dict(state='VERIFIED',time_beijing=now(),returncode=0,result_path=str(path),
                          output_sha256=output_hashes,metric_sha256=sha(folder/'METRICS.csv'),
                          per_type_sha256=sha(folder/'PER_TYPE.csv'),
                          mask_audit_sha256=sha(mask_audit), inference_rng_sha256=sha(inference_rng)))
        print('[VERIFIED]',task['task_id'],'F1=',metric['F1'],'BPMS=',metric['BPMS'],flush=True)
    except Exception as e:
        dump(status,dict(state='FAILED_OR_QA_BLOCKED',time_beijing=now(),error=str(e)))
        (folder/'ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    try: collect(run)
    except Exception:
        (folder/'COLLECTION_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('[NOTE] Task verified; aggregation needs checking. See COLLECTION_ERROR.txt',flush=True)

def states(run):
    answer=[]
    for r in load(run/'TASKS.json'):
        p=run/'tasks'/r['task_id']/'STATUS.json'
        s=load(p) if p.exists() else {'state':'NOT_STARTED'}
        answer.append(dict(task_id=r['task_id'],state=s['state'],error=s.get('error','')))
    return answer

def collect(run):
    with (run/'.collect.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        s=states(run)
        if not all(x['state']=='VERIFIED' for x in s):
            print('STATES:',pd.Series([x['state'] for x in s]).value_counts().to_dict(),flush=True); return
        tasks=load(run/'TASKS.json'); m=load(run/'MANIFEST.json')
        check_hashes(m['code_sha256']); check_hashes(m['input_sha256'])
        tables=[]; per=[]; checks={}
        for r in tasks:
            d=run/'tasks'/r['task_id']; st=load(d/'STATUS.json')
            checks[str(d/'METRICS.csv')]=st['metric_sha256']
            checks[str(d/'PER_TYPE.csv')]=st['per_type_sha256']
            check_hashes(st['output_sha256'])
            tables.append(pd.read_csv(d/'METRICS.csv')); per.append(pd.read_csv(d/'PER_TYPE.csv'))
        check_hashes(checks)
        signature=hashlib.sha256(json.dumps(checks,sort_keys=True).encode()).hexdigest()
        previous=run/'EVALUATION_LATEST.json'
        if previous.exists() and load(previous).get('signature')==signature:
            print('RESULTS:',load(previous)['path']); return
        table=pd.concat(tables,ignore_index=True)
        need(len(table)==len(tasks) and not table.duplicated(['dataset','seed','arm']).any(),'Incomplete results')
        paired=table.pivot(index=['dataset','display','seed'],columns='arm',values=METRICS)
        need(paired.notna().all().all(),'Incomplete pairs')
        delta=(paired.xs('FULL',axis=1,level=1)-paired.xs('NO_PRUNING',axis=1,level=1)).reset_index()
        delta=delta.rename(columns={k:'delta_'+k for k in METRICS})
        rows=[]
        for (ds,display),g in delta.groupby(['dataset','display'],sort=False):
            for k in METRICS:
                v=g['delta_'+k]
                rows.append(dict(dataset=ds,display=display,metric=k,n_seeds=len(v),
                                 mean_delta=float(v.mean()),sd_delta=float(v.std(ddof=1)) if len(v)>1 else np.nan,
                                 min_delta=float(v.min()),max_delta=float(v.max())))
        out=run/'evaluations'/(stamp()+'_REAL4_PAIRED')
        out.mkdir(parents=True,exist_ok=False)
        table.to_csv(out/'ALL_TASK_METRICS.csv',index=False)
        delta.to_csv(out/'PAIRED_DELTAS.csv',index=False)
        pd.DataFrame(rows).to_csv(out/'PER_DATASET_SEED_SUMMARY.csv',index=False)
        pd.concat(per,ignore_index=True).to_csv(out/'PER_REFERENCE_TYPE.csv',index=False)
        overview=pd.DataFrame(rows).pivot(index='display',columns='metric',values='mean_delta')
        text=('SF05A REAL4 paired evaluation\nDelta = FULL - NO_PRUNING.\n'
              'Seeds are computational repeats; four datasets are the scope of this test.\n\n'
              +overview[['F1','MCC','NMI','ARI','BPMS']].to_string()+'\n')
        (out/'READBACK.txt').write_text(text,encoding='utf-8')
        dump(out/'MANIFEST.json',dict(state='EVALUATED_CANDIDATE_NOT_PUBLISHED',time_beijing=now(),
              parent=str(run),input_sha256=checks,output_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
        dump(previous,dict(path=str(out),signature=signature,time_beijing=now()))
        print(text,'RESULTS:',out,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['submit','local','worker','status','collect'])
    p.add_argument('--root',default='/home/liyang/BioJiaheWang/RARECELL')
    p.add_argument('--run'); p.add_argument('--index',type=int)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]); p.add_argument('--concurrency',type=int,default=2)
    a=p.parse_args(); root=Path(a.root).resolve()
    if a.action in ['submit','local']:
        need(1<=a.concurrency<=4,'Concurrency must be 1..4'); plan(root,a.seeds,a.action,a.concurrency)
    else:
        run=resolve(root,a.run)
        if a.action=='worker':
            need(a.index is not None,'Worker index required'); worker(root,run,a.index)
        elif a.action=='collect': collect(run)
        else:
            print('RUN:',run,'\nARRAY:',load(run/'MANIFEST.json').get('job_id','local'))
            print(pd.DataFrame(states(run)).to_string(index=False))
            if (run/'EVALUATION_LATEST.json').exists():
                dest=Path(load(run/'EVALUATION_LATEST.json')['path']); print((dest/'READBACK.txt').read_text())
if __name__=='__main__': main()
