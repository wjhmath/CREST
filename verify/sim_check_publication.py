import ast,csv,gzip,hashlib,json,math,statistics,sys
from collections import Counter,defaultdict
from pathlib import Path
import fitz,openpyxl,numpy as np
root=Path('/home/liyang/BioJiaheWang/RARECELL');out=Path(sys.argv[1]);release=out/'supplied_manuscript'
source=release/'data/CREST_Source_Data.xlsx';supp=release/'data/CREST_Supplementary_Data.xlsx';pdf=release/'manuscript_source/figures/Figure2.pdf'
def sha(p):
 with p.open('rb') as f:
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def rd(p,sep=','):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=sep))
def store(n,rows):
 with (out/n).open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def block(w,s,starts,count):
 arr=list(w[s].values); header=arr[starts-1]
 return [dict({k:v for k,v in zip(header,r) if k},_row=i) for i,r in enumerate(arr[starts:starts+count],starts+1)]
def unique(rr,keys):
 a={tuple(r[k] for k in keys):r for r in rr}
 assert len(a)==len(rr),(keys,len(a),len(rr))
 return a
def val(x):
 return x if isinstance(x,(int,float)) else float(x)
def flip(x):
 return x.strip().lower() in ['1','true','1.0']
def ar(x):return statistics.mean(map(float,x))
def sem(x):
 q=list(map(float,x));return statistics.stdev(q)/math.sqrt(len(q))
def bucket(rows,cols):
 d=defaultdict(list)
 for r in rows:d[tuple(r[c] for c in cols)].append(r)
 return d
M=['F1','Precision','Recall','MCC','G_mean','Kappa']
d=rd(out/'sim_660_detection.tsv','\t');P=rd(out/'sim_420_partition.tsv','\t');T=rd(out/'sim_330_type_matches.tsv','\t');labs=rd(out/'sim_60_inputs.tsv','\t')
figdir=root/'scRareCell/paper_figures/Figure2_simulation/final/Figure2_COMPLETE_FINAL_v5_CREST_11methods/tables'
hist=rd(figdir/'simulated2_68k_v7_MAIN6_clustering_metrics_CREST.csv');norm=('scenario','dataset','method')
det=unique(d,norm); bp=unique(P,norm); oldclu=unique(hist,norm); types=unique(T,norm+('reference_type',)); oldtype=unique(rd(figdir/'per_rare_type_F1_long_11methods_CREST.csv'),norm+('rare_type',))
vtab=unique(rd(figdir/'simulated2_68k_v7_MAIN6_detection_metrics_11methods_CREST.csv'),norm)
displays={'Sim2-PBMC-1':'Sim-PBMC-1','Sim2-PBMC-3':'Sim-PBMC-2',**{'Sim2-Ratio-'+str(i):str(i)+'%' for i in range(1,5)}}
sup_names={k:(v+" gradient" if v.endswith("%") else v) for k,v in displays.items()};rev={v:k for k,v in displays.items()}; status=defaultdict(list); evidence=[]; exceptions=[]
def begin(sec,frame,e,keys,origin,which,tol):
 assert len(frame)==len(e) and set(unique(frame,keys))==set(e),(sec,len(frame),len(e))
 for r in frame:
    item=tuple(r[k] for k in keys);ev=e[item];title='/'.join(map(str,item))
    for k in which:
        a=r[k];v=ev[k]
        if isinstance(a,(float,int)) and not isinstance(a,bool):err=abs(float(v)-a);ok=math.isfinite(err) and err<=tol
        else:err=0. if str(v)==str(a) else 1.;ok=err==0.
        status[sec,k,origin,tol].append((r['_row'],err,ok))
        if not ok:exceptions.append(dict(section=sec,row=r['_row'],key=title,column=k,workbook_value=a,verified_reference=v,error=err,tolerance=tol))
def aggregate(rows,groups,definitions):
 out={}
 for key,grp in bucket(rows,groups).items():
    vals={}
    for k,(m,fn) in definitions.items(): vals[k]=len(grp) if fn=="n" else (sem if fn=="sem" else ar)(r[m] for r in grp)
    out[key]=vals
 return out
w=openpyxl.load_workbook(source,read_only=True,data_only=True);v=openpyxl.load_workbook(supp,read_only=True,data_only=True)
A=block(w,'Fig. 2a',5,660);As=block(w,'Fig. 2a',670,66);B=block(w,'Fig. 2b',5,330);Bs=block(w,'Fig. 2b',340,33);C=block(w,'Fig. 2c',5,110);Cs=block(w,'Fig. 2c',120,11);D=block(w,'Fig. 2d',5,420);Dh=block(w,'Fig. 2d',430,7);Ds=block(w,'Fig. 2d',442,42);Do=block(w,'Fig. 2d',489,7)
S2=block(v,'Table S2 composition',5,380);S2r=block(v,'Table S2 replicates',5,60);S3=block(v,'Table S3 simulated',5,660);S3g=block(v,'Table S3 scenario means',5,77);w.close();v.close()
enriched={}
for key,r in det.items():
 x=dict(r)
 for k in 'TP FP FN TN'.split():x[k]=int(r[k])
 x.update(n_cells=int(r['matched_ids']),n_true_rare=x['TP']+x['FN'],n_pred_rare=x['TP']+x['FP'],scenario_display=displays[key[0]],time_sec=float(vtab[key]['time_sec']))
 enriched[key]=x
for s,f in [('2a runs',A),('2c runs',C)]:
 b={k:r for k,r in enriched.items() if s=='2a runs' or k[0]=='Sim2-PBMC-3'}
 begin(s,f,b,norm,'原预测与真值',M+['n_pred_rare','scenario_display'],5.1e-7)
 begin(s,f,{k:vtab[k] for k in b},norm,'v5指标CSV',M+['n_pred_rare','time_sec'],1e-12)
# Preserve original report precision for means: F2a/c/g displayed metrics drawn from rounded v5 individual rows.
aexp=aggregate(A,['scenario','method'],{'F1_mean':('F1','mean'),'F1_sem':('F1','sem'),'n_replicates':('F1','n')})
begin('2a scenario summaries',As,aexp,('scenario','method'),'单次表等权/样本SEM',list(next(iter(aexp.values()))),1e-12)
cdefs={m+'_'+f:(m,f) for m in ['Precision','Recall','MCC','Kappa'] for f in ['mean','sem']};cdefs['n_replicates']=('F1','n')
cexp=aggregate(C,['scenario','method'],cdefs)
begin('2c summaries',Cs,cexp,('scenario','method'),'单次表等权/样本SEM',list(cdefs),1e-12)
# Formal match candidate indicated by workbook; reconstruct every confusion row from existing cell-level predictions.
bexp={}; corrected=[]
for k,grp in bucket(B,norm).items():
 pr=det[k]
 inp=next(r for r in labs if r['scenario']==k[0] and r['dataset']==k[1])
 lr=rd(root/inp['labels']); rr=rd(root/pr['result_csv']); mp={i['cell_id']: i for i in rr}
 ids=pr['cell_id_mapping'].split(' -> ')[1];ordered=[mp[i[ids]] for i in lr]
 pred=np.array([flip(i['is_rare_pred']) for i in ordered]);tru=np.array([i['true_label'] for i in lr])
 col=next((c for c in ['predicted_cluster','predicted_label'] if c in ordered[0]),None)
 cl=np.array([i[col] for i in ordered]) if col else np.where(pred,'rare_pred','abundant_pred')
 for r in grp:
    rt=r['rare_type'];mode=r['match_mode'];gm=(tru==rt)
    if mode.startswith('predicted_rare_cluster:'):
        nm=mode.split(':',1)[1]; mask=pred&(cl==nm)
        if not mask.any():
            mask=pred&(np.array([x[:-2] if x.endswith('.0') else x for x in cl])==(nm[:-2] if nm.endswith('.0') else nm))
    else:
        assert mode in ('empty_rare_set','binary_rare','all_predicted_rare');mask=pred.copy()
    tp=int(np.count_nonzero(gm&mask));fp=int(np.count_nonzero(~gm&mask));fn=int(np.count_nonzero(gm&~mask))
    e=dict(n_cells=len(tru),n_true_rare_type=int(gm.sum()),n_pred_rare_all=int(pred.sum()),n_pred_for_type=int(mask.sum()),TP=tp,FP=fp,FN=fn,Precision=tp/(tp+fp) if tp+fp else 0.,Recall=tp/(tp+fn) if tp+fn else 0.,F1=2*tp/(2*tp+fp+fn))
    sk=k+(rt,); bexp[sk]=e
    assert abs(e['F1']-float(types[sk]['empty_zero_rule_score']))<1e-12
    if abs(float(oldtype[sk]['F1'])-r['F1'])>1e-12: corrected.append(dict(scenario=k[0],dataset=k[1],method=k[2],rare_type=rt,workbook_row=r['_row'],v5_f1=oldtype[sk]['F1'],official_f1=r['F1'],v5_mode=oldtype[sk]['match_mode'],official_mode=mode))
begin('2b per-type',B,bexp,norm+('rare_type',),'原预测→终稿行候选/独立最大Dice',list(next(iter(bexp.values()))),1e-12)
bdefs={'mean_F1':('F1','mean'),'sem_F1':('F1','sem'),'mean_Precision':('Precision','mean'),'mean_Recall':('Recall','mean'),'mean_n_true':('n_true_rare_type','mean'),'mean_n_pred':('n_pred_for_type','mean'),'n_replicates':('F1','n')}
begin('2b type bars',Bs,aggregate(B,['scenario','rare_type','method'],bdefs),('scenario','rare_type','method'),'单重复与十次均值/SEM',list(bdefs),1e-12)
dexp={k:dict(F1=enriched[k]['F1'],BPMS=r['BPMS'],NMI=r['NMI'],ARI=r['ARI'],n_cells=enriched[k]['n_cells'],n_true_classes=r['n_classes'],n_pred_clusters=r['n_clusters']) for k,r in bp.items()}
begin('2d partitions',D,dexp,norm,'原分区与真值、原检测',list(next(iter(dexp.values()))),5.1e-7)
begin('2d historic clustering fields',D,{k:oldclu[k] for k in bp},norm,'v5逐次分区CSV',["task_id","ACC","CAA","NMI","ARI","AMI","Purity","Entropy","Homogeneity","Completeness","V_measure","status"],1e-12)
for sec,frame,group,defs in [('2d heatmap',Dh,['method'],{k:(k,'mean') for k in ['BPMS','NMI','ARI']}),('2d scenario scatter',Ds,['scenario','method'],{k:(k,'mean') for k in ['F1','BPMS']}),('2d overall scatter',Do,['method'],{'F1_mean':('F1','mean'),'F1_sem':('F1','sem'),'BPMS_mean':('BPMS','mean'),'BPMS_sem':('BPMS','sem'),'n_total_records':('F1','n')})]:
 begin(sec,frame,aggregate(D,group,defs),tuple(group),'本表420组数据相应分组均值/SEM',list(defs),1e-12)
s2exp={};s2rexp={}
for r in labs:
 matches=rd(root/r['labels']);counts=Counter((q['true_label'],flip(q['is_rare'])) for q in matches);key=(sup_names[r['scenario']],r['dataset'])
 for (t,israre),count in counts.items():s2exp[key+(('CD4+/CD25+ T Reg' if t=='CD4+/CD25 T Reg' else t),)]=dict(n_cells=count,proportion=count/len(matches),is_rare=int(israre))
 s2rexp[key]=dict(n_cells=len(matches),n_features=int(r['genes']),n_groups=len(counts),n_rare_groups=sum(int(z) for _,z in counts),n_rare_cells=sum(k for (_,z),k in counts.items() if z))
begin('S2 composition',S2,s2exp,('scenario','replicate','reference_group'),'原标签+H5AD',list(next(iter(s2exp.values()))),1e-12)
begin('S2 replicates',S2r,s2rexp,('scenario','replicate'),'原标签+H5AD',list(next(iter(s2rexp.values()))),1e-12)
s3exp={(sup_names[k[0]],k[1],k[2]):v for k,v in enriched.items()}
begin('S3 runs',S3,s3exp,('scenario_display','dataset','method'),'原660份逐细胞预测和真值',['n_cells','n_true_rare','n_pred_rare','TP','FP','FN','TN']+M,1e-12)
s3g={}
for r in S3g:
 k=r['method'],r['block'];g=[v for (s,ds,m),v in s3exp.items() if m==k[0] and (s==k[1] or k[1]=='All 60 datasets')];assert len(g) in (10,60)
 s3g[k]={m:ar(v[m] for v in g) for m in M+['FP']};s3g[k]['n_datasets']=len(g)
begin('S3 scenario means',S3g,s3g,('method','block'),'逐细胞复算后按10或60重复汇总',M+['FP','n_datasets'],1e-12)
store('sim_publication_six_changes.tsv',corrected)
# Calibrate PDF bars using the observed 0/1 tick labels, not any workbook value.
doc=fitz.open(pdf);page=doc[0];draw=page.get_drawings(); words=page.get_text('words')
palette={"d64f38":"CREST","2a9d8f":"SCA","4e79a7":"GapClust","3b5b92":"aKNNO","e09f3e":"FiRE","8e6c8a":"CellSIUS","b5654b":"GiniClust3","6baed6":"scCAD","b8a99a":"RaceID3","76b7b2":"EDGE","8c96a6":"CIARA"}
vectors=[]
for panel,ybase,width,y0,y1,group,summ in [('2a',300.598,17.374,58,310,list(displays),As),('2b',920.423,12.864,565,930,['CD34+','CD14+ Monocyte','Dendritic'],Bs)]:
 bars=sorted((dr for dr in draw if dr.get('fill') and abs(dr['rect'].width-width)<.025 and abs(dr['rect'].y1-ybase)<.025),key=lambda dr:dr['rect'].x0)
 assert len(bars)==len(group)*11
 ticks=[w for w in words if w[4] in ('0','1') and 61<w[0]<68 and y0<w[1]<y1]; cal={q[4]:q[1] for q in ticks};assert len(ticks)==2
 scale=cal['0']-cal['1']
 s={((r['scenario'] if panel=='2a' else r['rare_type']),r['method']):r for r in summ}
 for i,dr in enumerate(bars):
    rect=dr['rect'];xc=(rect.x0+rect.x1)/2;m=palette[''.join(f'{round(c*255):02x}' for c in dr['fill'])];label=group[i//11];r=s[label,m]
    height=(rect.y1-rect.y0)/scale; targetm=r['F1_mean' if panel=='2a' else 'mean_F1'];targets=r['F1_sem' if panel=='2a' else 'sem_F1']
    segments=[o['rect'] for o in draw if o['type']=='s' and abs(o['rect'].x0-xc)<.002 and o['rect'].width<.002 and abs((o['rect'].y0+o['rect'].y1)/2-rect.y0)<.005 and len(o['items'])==1 and o['items'][0][0]=='l']
    assert segments,(panel,i,m,targets)
    errbar=min(segments,key=lambda g:abs((g.y0+g.y1)/2-rect.y0)); sem_geom=errbar.height/(2*scale)
    vectors.append(dict(panel=panel,group=label,method=m,workbook_row=r['_row'],workbook_F1_mean=targetm,PDF_F1_mean=height,mean_abs_error=abs(targetm-height),workbook_F1_SEM=targets,PDF_F1_SEM=sem_geom,SEM_abs_error=abs(targets-sem_geom),scale_points_per_F1=scale))
doc.close()
store('sim_publication_99_PDF_bars.tsv',vectors)
summary=[]
for (sec,k,origin,tol),checks in status.items():
 summary.append(dict(section=sec,column=k,comparison=origin,n=len(checks),first_workbook_row=min(c[0] for c in checks),last_workbook_row=max(c[0] for c in checks),max_absolute_error=max(c[1] for c in checks),tolerance=tol,differences=sum(not c[2] for c in checks)))
store('sim_publication_fields.tsv',summary)
if exceptions:store('sim_publication_differences.tsv',exceptions)
elif (out/'sim_publication_differences.tsv').exists():raise RuntimeError("historic differences artifact, inspect")
report={"source_workbook_sha256":sha(source),"supplement_workbook_sha256":sha(supp),"figure2_sha256":sha(pdf),"source_files":{n:str(p.relative_to(out)) for n,p in [('source_workbook',source),('supplement_workbook',supp),('figure2',pdf)]},"matched_row_coverage":{"2a":[660,66],"2b":[330,33],"2c":[110,11],"2d":[420,7,42,7],"Table S2":[380,60],"Table S3":[660,77]},"workbook_value_comparisons":sum(v['n'] for v in summary),"differences":len(exceptions),"corrected_rows_vs_v5":len(corrected),"vectors":{panel:{"bars":len([r for r in vectors if r['panel']==panel]),"max_mean_error":max(r['mean_abs_error'] for r in vectors if r['panel']==panel),"max_sem_error":max(r['SEM_abs_error'] for r in vectors if r['panel']==panel)} for panel in ['2a','2b']}}
(out/'sim_publication_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
if exceptions:print('differences examples',exceptions[:4])
