import collections, csv, datetime, gzip, hashlib, json, math, re, sys
from pathlib import Path
import h5py, numpy as np, io, zipfile
from scipy.sparse import csc_matrix
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from statistics import mean
from functools import lru_cache
root=Path.cwd()
base=Path("scRareCell/paper_figures"); out=Path(sys.argv[1])
prev=Path("/home/liyang/BioJiaheWang/CREST_repository_audit/step01_20261207")
if out.resolve().parent != prev.parent or not out.is_dir():
 raise ValueError("Use an existing output directory directly under CREST_repository_audit")
def cs(p):
 p=Path(p)
 with (gzip.open(p,"rt",encoding="utf-8-sig",newline="") if p.suffix==".gz" else p.open(encoding="utf-8-sig",newline="")) as f:return list(csv.DictReader(f))
def js(p):return json.loads(Path(p).read_text())
def normalize(p):
 p=Path(p)
 return str(p.relative_to(root) if p.is_absolute() else p)
def sha(p):
 p=normalize(p)
 return hash_rel(p)
@lru_cache(None)
def hash_rel(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
 return h.hexdigest()
refs=[]; results=[]; details={}; causes={}
def use(fig,stage,p,recorded=None,hash_now=True):
 s=normalize(p); f=Path(s)
 if not f.is_file():raise ValueError("missing "+s)
 value=sha(f) if hash_now else ""
 refs.append([fig,stage,s,f.stat().st_size,value,recorded or "",("一致" if value==recorded else "有差异") if recorded and value else "现场重新计算" if value else "路径与大小"])
 return f
def chk(fig,name,observed,match,proof):
 results.append([fig,name,"通过" if match else "需解释",json.dumps(observed,ensure_ascii=False,sort_keys=True),proof])
def eq(a,b):
 try:return abs(float(a)-float(b))<1e-9
 except (TypeError,ValueError):return a==b
def flag(x):return str(x).strip().lower() in ("1","1.0","true","yes")
def keyed(rows,col):
 d={r[col]:r for r in rows}
 if len(d)!=len(rows) or "" in d: raise ValueError("nonunique/empty ID "+col)
 return d
def anchor(fig,stage,folder,pats):
 for pat in pats:
  matches=sorted(folder.glob(pat)); assert matches, (folder,pat)
  for p in matches: use(fig,stage,p)
def conf(true,pred,truth_col=None):
 # historical inputs carry two ID conventions; admit only bijective joins and identical truth vectors.
 possibilities=[]
 for a in ("cell_id_obs","cell_id"):
  if not pred or a not in pred[0]:continue
  try: ps=keyed(pred,a)
  except ValueError:continue
  for b in ([truth_col] if truth_col else ["cell_id","cell_id_alt"]):
   if b not in true[0]:continue
   try:ts=keyed(true,b)
   except ValueError:continue
   if set(ps)!=set(ts):continue
   truth_vec=tuple(flag(ts[r[a]]["is_rare"]) for r in pred)
   counts=collections.Counter(("TP" if flag(r["is_rare_pred"]) else "FN") if v else ("FP" if flag(r["is_rare_pred"]) else "TN") for r,v in zip(pred,truth_vec))
   possibilities.append((a+" -> "+b,truth_vec,{k:counts[k] for k in ("TP","FP","FN","TN")}))
 if not possibilities or any(x[1]!=possibilities[0][1] for x in possibilities):return None
 return {"mapping":[x[0] for x in possibilities],"counts":possibilities[0][2]}
def csvout(p,header,arr):
 with (out/p).open("w",encoding="utf8",newline="") as f:
  w=csv.writer(f,delimiter="\t",lineterminator="\n");w.writerow(header);w.writerows(arr)
def f4():
 fig="F4"; d=base/"Figure4_pancreas"; v3=d/"runs/reference_style_v3/20261005_212641_76459";v4=d/"runs/story_extension_v4/20261005_221258_76459"
 audit=js(use(fig,"v3 输入指纹",v3/"audit/figure_audit.json"))
 for k,v in audit["inputs"].items():
  if isinstance(v,dict) and "path" in v and "sha256" in v:use(fig,"v3 锁定 "+k,v["path"],v["sha256"])
 coord=cs(use(fig,"v3 逐细胞",v3/"source_data/cell_coordinates_and_labels.csv.gz"))
 pred=keyed(cs(audit["inputs"]["result"]["path"]),"cell_id_obs"); labs=keyed(cs(audit["inputs"]["labels"]["path"]),"cell_id")
 coord=keyed(coord,"cell_id")
 both=set(coord)==set(pred)==set(labs) and all(r["predicted_label"]==pred[k]["predicted_label"] and flag(r["is_rare_pred"])==flag(pred[k]["is_rare_pred"]) and r["reference"]==labs[k]["true_label"] for k,r in coord.items())
 chk(fig,"保存的预测、真值与 v3 图面逐 ID 对齐",len(coord),both,"预测采用 cell_id_obs、真值采用 cell_id，核对标签、簇和稀有判定")
 raw=sorted(Path("data/yuanshi/GSE84133_unzipped").glob("*human*.csv.gz")); freq=collections.Counter()
 for p in raw:
  use(fig,"原始 human 输入",p)
  with gzip.open(p,"rt",newline="") as f:
   rd=csv.reader(f); idx=next(rd).index("assigned_cluster")
   for line in rd:freq[line[idx]]+=1
 fr=collections.Counter(r["reference"] for r in coord.values())
 chk(fig,"四份人胰腺原表与 v3 的参考类型频数",dict(freq),freq==fr and len(raw)==4,"按 process_GSE84133.py 的 human 文件规则读取 assigned_cluster，再与图面逐类型计数比较")
 score=keyed(cs(use(fig,"β 程序评分",v4/"source_data/beta_program_scores.csv")),"cell_id")
 beta={k:r for k,r in coord.items() if r["reference"]=="beta"}
 counts=collections.Counter(v["group"] for v in score.values()); want={"R3":374,"R12":175,"Other beta":1976}
 fits=set(score)==set(beta) and all(score[k]["group"]==(r["alias"] if r["alias"] in ("R3","R12") else "Other beta") for k,r in beta.items())
 chk(fig,"β 细胞程序表的分组成员",dict(counts),fits and counts==want,"按参考 beta 和已保存的 R3/R12 别名独立重数，区别于全体细胞中的簇计数")
 audit4=js(use(fig,"v4 审计",v4/"audit/extension_audit.json"))
 p4=v4/"audit/extension_script_sha256.txt"; sig=p4.read_text().strip().split()[0]; use(fig,"v4 扩展源码",d/"scripts/story_extension_v4/extend_20261005_221258_76459.py",sig)
 anchor(fig,"处理代码及绘图入口",Path("."),["process/process_GSE84133.py",str(d/"scripts/story_compact_v84_clean/render_20261006_002525_76459.py")])
 details[fig]={"all_cell_alias_counts":dict(collections.Counter(r["alias"] for r in coord.values())),"figure_audit_result_alignment":audit["result_alignment"],"v4_group_counts_record":audit4["group_counts"]}
def f5():
 fig="F5";d=base/"Figure5_kidney"; w=d/"runs/full_GSE139107_v1/20261006_180723_76459"
 raw=js(use(fig,"GSE139107 原始来源清单",w/"audit/raw_manifest.json"))
 for r in raw:use(fig,"下载数据与记录对照",d/"cache/GSE139107/raw"/r["file"],r["sha256"])
 cmd=js(use(fig,"历史调用",w/"audit/model_command_FULL.json"));use(fig,"原指令中的核心程序","scRareCell/run_rarecell.py",cmd["runner_sha256"])
 use(fig,"历史输入矩阵",w/"prepared/model_input_full.h5ad",cmd["model_input_sha256"])
 pr=cs(use(fig,"发现队列冻结预测",w/"source_data/ID_aligned_predictions_FULL.csv.gz"))
 xy=cs(use(fig,"v4 显示坐标",d/"drafts/Figure5_BEAUTIFIED_v4/20261030_014301_54493/source_data/panel_b_display_coordinates.csv.gz"))
 pid=keyed([r for r in pr if flag(r["pt_scope"])],"model_id"); panel=keyed(xy,"model_id")
 state_count=collections.Counter(r["state"] for r in xy)
 def state(r):
  c=r["predicted_label"]
  return "C"+c if c in ("8","12","15","17") else "C1r" if c=="1" and flag(r["is_rare_pred"]) else "Other"
 match=set(pid)==set(panel) and all(state(pid[k])==r["state"] and flag(pid[k]["is_rare_pred"])==flag(r["is_rare_pred"]) for k,r in panel.items())
 chk(fig,"全队列→PT 子集→面板 b 状态",{"all":len(pr),"PT":len(pid),"states":dict(state_count),"libraries":len(set(r["library_id"] for r in pr)),"stages":len(set(r["stage"] for r in pr))},match and sum(state_count.values())==50175,"逐个 model_id 核对五类状态及 Other；C1r 同时要求 C1 和 rare")
 cal=d/"analysis/C8_reference_calibration/20261007_204028_76459"; rule=js(use(fig,"校准规则",cal/"calibration_rule.json"));outcal={}
 for side,field in [("R","Reference_calibrated"),("L","Same_absolute_cutoff")]:
  tab=cs(use(fig,"空间切片固定判定 "+side,cal/f"Day14{side}_reference_calibrated_calls.csv.gz"))
  residual=sum((flag(r["PT_gate"]) and float(r["score"])>=rule["threshold"])!=flag(r[field]) for r in tab)
  outcal[side]={"section_cells":len(tab),"PT_gate":sum(flag(r["PT_gate"]) for r in tab),"selected":sum(flag(r[field]) for r in tab),"rowwise_differences":residual}
 chk(fig,"Day14R 与 Day14L 使用冻结阈值",{"recorded_threshold":rule["threshold"],"sections":outcal},all(o["rowwise_differences"]==0 for o in outcal.values()),"逐个切片细胞按 PT_gate 和历史阈值核对存储标签；R 用于校准，L 用同一绝对阈值。按切片解释。")
 rep=d/"runs/GSE207020_replication_v1/20261006_202957_76459"
 ext=cs(use(fig,"独立队列文库丰度",rep/"posthoc_replication_v2/source_data/GSE207020_library_abundance.csv"))
 delta=max(abs(float(r["percent_sample"])-100*int(r["n_group_cells"])/int(r["n_sample_cells"])) for r in ext)
 chk(fig,"外部 GSE207020 文库丰度表",{"rows":len(ext),"distinct_libraries":len({r["sample"] for r in ext}),"max_pct_error":delta},delta<1e-4,"按每个文库细胞数和簇细胞数独立核算百分比；发现集 24 个文库不得解释为 24 只独立动物")
 anchor(fig,"发现、外部处理与渲染",d,["runs/full_GSE139107_v1/*/run_full.py","runs/GSE207020_replication_v1/*/prepare_GSE207020.py","drafts/Figure5_SAFE_F_BIG_v7/20261030_202127_49350/render_figure5_f_bigger.py"])
 use(fig,"外部原始归档",d/"external_validation_v1/raw/GSE207020/GSE207020_RAW.tar",hash_now=False)
def f6():
 fig="F6";d=base/"Figure6_proteomics";a=d/"analysis/Marfan_Aorta";rt=d/"figures/Marfan_Aorta/layout_v14/run_05b58639e713";sd=rt/"source_data_v13_unchanged";src=d/"sources/Marfan_Aorta_MSV000097486"
 orig=src/"Marfan_Saddic2026_mmc1.xlsx";use(fig,"原始质谱研究定量工作簿",orig,(src/"SHA256SUMS.txt").read_text().split()[0])
 p42=a/"scRareCell_v7/seed_42"; adapter=js(use(fig,"蛋白组适配审计",p42/"ADAPTER_AUDIT.json")); use(fig,"适配日志中的核心指纹","scRareCell/run_rarecell.py",adapter["core_sha256"])
 pr=keyed(cs(use(fig,"seed 42 冻结预测",p42/"aligned_predictions.csv")),"model_id")
 via=keyed(cs(use(fig,"v14 所带 v13 显示表",sd/"ALL_CELL_DISPLAY.csv")),"model_id")
 counts=collections.Counter(r["predicted_cluster"] for r in via.values());chk(fig,"蛋白组原预测到显示表",{"cells":len(via),"clusters":len(counts),"C20":counts["20"],"C15":counts["15"],"adapter":adapter["adapter"]},set(pr)==set(via) and all(pr[k]["cluster"]==r["predicted_cluster"] for k,r in via.items()) and counts["20"]==59 and counts["15"]==94,"按 model_id 对齐 seed 42 与图 6a 的全部细胞")
 pairs=cs(use(fig,"v9 实际配对",a/"identity_confirm_v9_short/MATCHED_PAIRS.csv")); fc=cs(use(fig,"v14 面板 f",sd/"F_FROZEN_MATCHED_PAIRS.csv"))
 relevant=[r for r in pairs if (r["cluster"],r["comparison"]) in [("20","other_cells"),("15","other_SMC1to6")]]
 ok=all(r["target_id"] in via and r["control_id"] in via and via[r["target_id"]]["technical_batch"]==via[r["control_id"]]["technical_batch"] and via[r["target_id"]]["predicted_cluster"]==r["cluster"] for r in relevant)
 def key(r):return r["target_id"],r["control_id"],r["batch"]
 cm=collections.Counter(r["cluster"] for r in relevant); same={key(r) for r in fc}=={key(r) for r in relevant if r["cluster"]=="15"}
 chk(fig,"覆盖度匹配的历史配对记录",dict(cm),ok and same and cm=={"20":59,"15":57},"按目标/对照 ID、簇及技术批次核对；面板 f 保留 C15 的 57 对，蛋白级有效对数仍按直接实测过滤")
 anchor(fig,"工作簿整理、适配与历史排版",d,["scripts/marfan_extract_compact_v4.py","scripts/marfan_prepare_v6.py","scripts/marfan_run_v7.sh","scripts/marfan_posthoc_v8.py","scripts/marfan_confirm_v9_short.py","figures/Marfan_Aorta/layout_v14/run_05b58639e713/render_source.py"])
def f7():
 fig="F7";d=base/"Figure7_spatial"; ds="XeniumPrime5K_MouseBrain_XOA300";src=d/"sources"/ds/"raw";r=d/"runs"/ds/"scRareCell_v4/seed_42";v17=d/"figures"/ds/"paper_v17_reference_contrast/run_3fb515934a25"
 m=js(use(fig,"运行输入版本",r/"RUN_INPUT.json"));g=js(use(fig,"实际运行守卫",r/"CORE_RUNTIME_GUARDS.json"))
 for p,h in m["core_sha256"].items(): use(fig,"历史锁定的核心",p,h)
 use(fig,"空间数据处理",d/"scripts/figure7_prepare_rna_v3.py"); use(fig,"历史运行快照",r/"runner_source.py",m["wrapper_sha256"])
 raw=use(fig,"原始 Xenium 矩阵",src/"cell_feature_matrix.h5");rcells=cs(use(fig,"原始 Xenium 坐标",src/"cells.csv.gz"))
 with h5py.File(raw,"r") as h:
  matrix=h["matrix"]; ft=[t.decode() for t in matrix["features"]["feature_type"][:]];types=collections.Counter(ft);bcs=[x.decode() for x in matrix["barcodes"][:]];hbar=set(bcs)
  rna=csc_matrix((matrix["data"][:],matrix["indices"][:],matrix["indptr"][:]),shape=tuple(matrix["shape"][:]))[np.array(ft)=="Gene Expression",:].tocsc();rna.sum_duplicates()
  sums=np.asarray(rna.sum(axis=0,dtype=np.int64)).ravel(); genes=np.diff(rna.indptr)
 pr=keyed(cs(use(fig,"空间冻结预测",r/"aligned_predictions.csv")),"model_id")
 aa=keyed(cs(use(fig,"v17 面板 a 细胞",v17/"PANEL_A_CELL_DISPLAY.csv.gz")),"model_id")
 raw_ids={x["cell_id"] for x in rcells}; ids={r["source_cell_id"] for r in pr.values()}
 qc=keyed(cs(use(fig,"制备 v3 逐细胞 QC",d/"analysis"/ds/"prepare_v3/QC_ALL_CELLS.csv.gz")),"source_cell_id")
 obs=keyed(rcells,"cell_id");accepted={k for i,k in enumerate(bcs) if sums[i]>=100 and genes[i]>=50 and float(obs[k]["cell_area"])>0}
 qc_ok=set(qc)==hbar and all(int(qc[k]["rna_counts"])==sums[i] and int(qc[k]["n_genes"])==genes[i] and flag(qc[k]["primary_pass"])==(k in accepted) for i,k in enumerate(bcs))
 chk(fig,"原始细胞矩阵、坐标、QC 与冻结预测",{"qc_passed":len(accepted),"qc_excluded":len(hbar-accepted),"matrix_barcodes":len(hbar),"raw_coordinates":len(raw_ids),"frozen_predictions":len(ids),"model_missing_from_matrix":len(ids-hbar),"feature_types":dict(types),"historical_preprocessing":g["dataset_calls"][0]["preprocessing"]},qc_ok and raw_ids==hbar and accepted==ids and len(ids)==62455 and types["Gene Expression"]==5006,"从原始矩阵只取 Gene Expression，逐细胞核对 RNA 总数≥100、检测基因≥50、面积>0 及保存的 QC，最后与冻结预测比对细胞集合")
 ct=keyed(cs(use(fig,"v17 面板 a 冻结计数",v17/"PANEL_A_TARGET_COUNTS.csv")),"target"); near=cs(use(fig,"v17 面板 h 各中心",v17/"PAIRED_NEAR_FAR_PER_CENTRE.csv.gz"))
 assert set(aa)==set(pr)
 for cl,hi in [("25","reference_Car3_highlight"),("27","reference_CHOR_highlight")]:
  selected={k for k,r in pr.items() if r["cluster"]==cl};ref={k for k,r in aa.items() if flag(r[hi])};expected=ct[cl]
  centres={r["model_id"] for r in near if r["cluster"].lstrip("C")==cl}
  observed=[len(ref),len(selected),len(ref&selected)];frozen=[int(expected[k]) for k in ("shown_reference_q08","predicted_cells","overlap_supported")]
  chk(fig,"空间 C"+cl+" 参考、预测、交集及邻域中心",{"ref_pred_overlap":observed,"paired_centres":len(centres)},observed==frozen and centres==selected and all(pr[k]["cluster"]==r["cluster42"] for k,r in aa.items()),"从 seed 42 预测与 v17 参考标记独立计算集合；同时检查面板 h 的每个中心 ID")
 anchor(fig,"空间参照及 v17 绘图入口",d,["scripts/figure7_allen_reference_v9.py","scripts/figure7_spatial_review_v5.py","figures/*/paper_v17_reference_contrast/run_3fb515934a25/render_source.py"])
def f8():
 fig="F8";d=base/"Figure8_clonal_fate"; w=d/"GSE279162_v1";r=w/"runs/seed_42";v=w/"analysis/figure8_dense_v22/run_20261021_213824_104341"
 hist=js(use(fig,"seed 42 程序输入",r/"RUN_INPUT.json"))
 for p,h in hist["core"].items():use(fig,"运行锁定的核心",p,h)
 for p in sorted((w/"sources").glob("*filtered_matrix.mtx.gz")):use(fig,"各样本 RNA 原始矩阵",p,hash_now=False)
 use(fig,"原始输入与谱系准备",w/"prepared/MANIFEST.json",hist["prepared"])
 pr=keyed(cs(use(fig,"基线冻结预测",r/"PREDICTIONS.csv")),"model_id")
 xy=keyed(cs(use(fig,"v22 面板 a",v/"source_data/A_frozen_coordinates.csv.gz")),"model_id")
 meta=keyed(cs(use(fig,"基线元数据和谱系",w/"prepared/BASELINE_METADATA_HOLDOUT.csv.gz")),"model_id")
 counts=collections.Counter(x["cluster"] for x in pr.values())
 chk(fig,"基线模型预测与 v22 坐标",{"cells":len(pr),"C11":counts["11"],"C12":counts["12"],"C13":counts["13"]},set(pr)==set(meta)==set(xy) and all(x["cluster"]==pr[k]["cluster"] for k,x in xy.items()) and [counts[str(c)] for c in [11,12,13]]==[355,188,181],"从 seed 42 与保存的 model_id 对齐，再数预处理基线细胞")
 per=collections.defaultdict(collections.Counter)
 for k,r0 in meta.items():
  if r0["barcode_lineage"]:per[r0["barcode_lineage"]][pr[k]["cluster"]]+=1
 groups={k:sub for k,sub in per.items() if sum(sub.values())>=2}
 clones=keyed(cs(use(fig,"v22 克隆面板",v/"source_data/D_aligned_clones.csv.gz")),"barcode_lineage")
 held=cs(use(fig,"保存的终点细胞与谱系",w/"prepared/CELL_LINEAGE_HOLDOUT.csv.gz"))
 arm_cols=[s for s in next(iter(clones.values())) if s.startswith("recovered_")]
 recovery=collections.defaultdict(set)
 for h in held:
  if not flag(h["pretreatment"]) and h["barcode_lineage"]:recovery[h["barcode_lineage"]].add(h["sample"])
 diff=collections.Counter();ng=collections.Counter()
 for k,c in groups.items():
  row=clones[k];n=sum(c.values()); g=("C11_and_C12" if c["11"] and c["12"] else "C11_only" if c["11"] else "C12_only" if c["12"] else "Neither")
  ng[g]+=1
  if g!=row["group"] or n!=int(row["baseline_cells"]):diff["baseline"]+=1
  for i in range(16):
   if abs(c[str(i)]/n-float(row["frac_C"+str(i)]))>1e-7:diff["cluster_frac"]+=1
  for a in arm_cols:
   if (a[10:] in recovery[k])!=flag(row[a]):diff["recovery"]+=1
 chk(fig,"816 个克隆的分组、组成及六种终点回收",{"multicell_clones":len(groups),"assigned_lineages":len(per),"group_counts":dict(ng),"treatment_calls":len(arm_cols)*len(groups),"differences":dict(diff)},not diff and set(groups)==set(clones) and len(groups)==816,"由保存的基线条形码与预测重新分组，逐个核对 16 簇比例；按对应终点样本有无同一谱系核对回收指示")
 anchor(fig,"原始资料和分析脚本",d,["scripts/figure8_fetch_official.py","scripts/figure8_clonal_v1.py","scripts/figure8_v20_integrated.py","scripts/figure8_v21_biology.py","scripts/figure8_v22_dense.py"])
 details[fig]={"barcode_assignment_scope":js(w/"prepared/PREPARE_REPORT.json")["author_assignment_exact_results_verified"],"hvg_runtime_guard":js(r/"CORE_GUARDS.json")["no_HVG_fallback"]}
def s3():
 fig="S3"; s=base/"Supplementary"; w=s/"runs/SF05E_NATIVE_CONFIRM5/20261112_212013_204559_SF05E_NATIVE_CONFIRM5_v1"; ev=w/"evaluations/20261113_010423_651869"
 prov=js(use(fig,"冻结评价来源",ev/"PROVENANCE.json")); manifest=js(use(fig,"确认运行清单",w/"MANIFEST.json",prov["manifest_sha256"]))
 for k in ["core_sha256","bundle_sha256","provenance_sha256"]:
  for p,h in manifest[k].items():use(fig,k,p,h)
 rows=cs(use(fig,"45 份评价",ev/"ALL_METRICS.csv",prov["output_sha256"].get(str((ev/"ALL_METRICS.csv").resolve()))))
 ref={(r["dataset"],int(r["seed"]),r["arm"]):r for r in rows};tasks={(r["dataset"],int(r["seed"])):r for r in manifest["tasks"]}
 checked=0; mism=[];metrics=["F1","MCC","Precision","Recall","NMI","ARI","BPMS"]
 for path,h in prov["worker_status_sha256"].items():
  st=js(use(fig,"原始 worker 状态",path,h));dataset,seed=st["dataset"],int(st["seed"]);task=tasks[dataset,seed]
  truth=cs(use(fig,"锁定真值",task["truth_path"],task["inputs"].get(task["truth_path"])))
  for arm,p in st["predictions"].items():
   pred=cs(use(fig,"原始模型冻结预测",p,st["output_sha256"].get(p)))
   v=conf(truth,pred,task["id_key"]) or conf(truth,pred)
   metrics0=st["metrics"][arm]
   ok=v is not None and all(v["counts"][k]==int(metrics0[k]) for k in ("TP","FP","TN","FN")) and all(eq(ref[dataset,seed,arm][m],metrics0[m]) for m in metrics)
   if ok:checked+=1
   else:mism.append([dataset,seed,arm,v, {k:metrics0.get(k) for k in ("TP","FP","TN","FN")}])
 chk(fig,"原始保存预测、worker 评价和汇总表",{"verified_arms":checked,"total":len(ref),"worker_count":len(prov["worker_status_sha256"]),"differences":mism},checked==len(ref)==45,"按每次历史任务的标签键重新核对四格计数，再逐项比较 worker 的七项指标与表")
 paired=cs(use(fig,"配对效应历史输出",ev/"EQUAL_DATASET_PAIRED_EFFECTS.csv")); pp={}
 for arm in ["NO_PRUNING","NO_MIX"]:
  for m in metrics:
   val=mean(mean(float(ref[d,se,"FULL"][m])-float(ref[d,se,arm][m]) for se in [42,43,44]) for d in prov["datasets"])
   stored=next(float(r["mean_delta"]) for r in paired if r["removed_arm"]==arm and r["metric"]==m)
   assert eq(val,stored)
   pp[arm+"/"+m]=round(100*val,6)
 chk(fig,"5 数据集 ×3 种子成对差值，14 项等权均值",pp, abs(pp["NO_PRUNING/F1"]-3.006579)<1e-6 and abs(pp["NO_MIX/F1"]-0.324395)<1e-6,"先配对同数据集/种子，再按五个数据集等权；F1 单位为百分点")
 details[fig]={"source_kind_counts":dict(collections.Counter(r["source_kind"] for r in rows)),"selection_seed":prov["selection_seed"],"confirmation_only":prov["separately_reported_validation_seeds"]}
def s4():
 fig="S4"; s=base/"Supplementary";d=s/"figures/matched_input_leiden/source_data"
 prs=cs(use(fig,"冻结配对输入",d/"input_pairs.csv"));score=cs(use(fig,"保存的 270 行评价",d/"scores_by_seed.csv"))
 sc={(r["dataset"],int(r["seed"]),r["method"],r["resolution"]):r for r in score}
 done=0; bad=[]; scan_rows=0; scan_bad=[]; max_partition=0.0
 for r in prs:
  for k in ["full","single","embedding","truth","h5ad","replay_audit"]:
   use(fig,"历史配对："+k,r[k],r["replay_sha256"] if k=="replay_audit" else r[k+"_sha256"])
  zip_path=use(fig,"按原始逐细胞分辨率缓存核对",s/"runs/matched_input_leiden/pairs"/(r["dataset"]+"_seed"+r["seed"]+".zip"))
  with zipfile.ZipFile(zip_path) as z, z.open("predictions.csv") as cache:
   pred_cache=list(csv.DictReader(io.TextIOWrapper(cache,encoding="utf8")))
  tr=cs(r["truth"]);pred=cs(r["full"]);v=conf(tr,pred)
  k=keyed(pred_cache,"cell_id_obs")
  possible=[]
  for idfield in ("cell_id","cell_id_alt"):
   if idfield not in tr[0]:continue
   try:t=keyed(tr,idfield)
   except ValueError:continue
   if set(k)==set(t):possible.append([(t[id]["true_label"],flag(t[id]["is_rare"])) for id in k])
  assert possible and all(alt==possible[0] for alt in possible)
  labels=[t for t,flag0 in possible[0]]; truth_rare=np.array([flag0 for t,flag0 in possible[0]],dtype=bool)
  for prefix in [x[:-5] for x in pred_cache[0] if x.endswith("_rare")]:
   parl=[q[prefix+"_label"] for q in pred_cache]; called=np.array([flag(q[prefix+"_rare"]) for q in pred_cache],dtype=bool)
   tp=int(np.count_nonzero(truth_rare&called));fp=int(np.count_nonzero(~truth_rare&called));fn=int(np.count_nonzero(truth_rare&~called));tn=int(np.count_nonzero(~truth_rare&~called))
   kk=(r["dataset"],int(r["seed"]),"CREST","") if prefix=="CREST" else (r["dataset"],int(r["seed"]),"Leiden",str(float(prefix.split("_")[1])))
   comp=sc[kk]; part_err=max(abs(float(comp["ARI"])-adjusted_rand_score(labels,parl)),abs(float(comp["NMI"])-normalized_mutual_info_score(labels,parl,average_method="arithmetic")))
   max_partition=max(max_partition,part_err)
   if (tp,fp,fn,tn)==tuple(int(comp[t]) for t in ("TP","FP","FN","TN")) and part_err<1e-9:scan_rows+=1
   else:scan_bad.append([kk,tp,fp,fn,tn,part_err])

  rr=sc[r["dataset"],int(r["seed"]),"CREST",""]
  if v and all(v["counts"][k]==int(rr[k]) for k in ("TP","FP","TN","FN")):done+=1
  else:bad.append([r["dataset"],r["seed"],v,{k:rr[k] for k in ("TP","FP","TN","FN")}])
 chk(fig,"逐细胞核对 30 组 CREST 的四格计数",{"verified":done,"mismatches":bad},done==len(prs)==30,"从每组锁定的 FULL 预测和真值按细胞 ID 重数，比较 scores_by_seed 的 CREST 行；单分辨率指标的下一项检查使用各行已有计数")
 chk(fig,"从 30 个历史缓存核对全 270 个方法/分辨率单元",{"verified":scan_rows,"mismatches":scan_bad,"max_ARI_NMI_absolute_error":max_partition},scan_rows==270 and not scan_bad,"按缓存 predictions.csv 的 cell_id_obs 一对一连到真值，逐项重数 TP/FP/FN/TN，按既有分区重新计算算术平均 NMI 与 ARI；无邻图构建及 Leiden 运行")
 # All stored rows, do not recalculate partitions.
 err=max(abs(2*int(r["TP"])/(2*int(r["TP"])+int(r["FP"])+int(r["FN"]))-float(r["F1"])) for r in score)
 sets=sorted({r["dataset"] for r in score}); display={r["dataset"]:r["display"] for r in score}
 def group(ds,method,res):
  return mean(float(sc[ds,se,method,res]["F1"]) for se in [42,43,44])
 resolutions=sorted({r["resolution"] for r in score if r["method"]=="Leiden"},key=float)
 av={m:mean(group(ds,method,r) for ds in sets) for m,method,r in [("CREST","CREST",""),("Leiden_0.5","Leiden","0.5")]}
 best={display[ds]:float(max(resolutions,key=lambda r:group(ds,"Leiden",r))) for ds in sets}
 chk(fig,"270 行计数与检测 F1、跨数据集平均、面板 h",{"max_F1_error":err,"dataset_balanced_F1":av,"best_per_dataset":best},len(sc)==270 and err<1e-9 and abs(av["CREST"]-.647093)<1e-6 and abs(av["Leiden_0.5"]-.637123)<1e-6,"各数据集先平均三次计算重复，再对十个数据集等权；逐行使用普通二元检测 F1")
 anchor(fig,"历史分析代码",s,["scripts/run_matched_input_leiden.py","scripts/audit_matched_input_leiden.py","scripts/_matched_input_leiden/engine.py","scripts/_matched_input_leiden/recovery.py","scripts/_matched_input_leiden/publish.py"])
for fig,fn in [("F4",f4),("F5",f5),("F6",f6),("F7",f7),("F8",f8),("S3",s3),("S4",s4)]:
 try:fn()
 except Exception as ex:
  import traceback
  causes[fig]=traceback.format_exc()
 print("processed",fig,"checks",len(results),"errors",list(causes),flush=True)
with (prev/"figures_register.tsv").open() as f:fg={r["figure"]:r for r in csv.DictReader(f,delimiter="\t")}
for fig in ["F4","F5","F6","F7","F8","S3","S4"]:
 r=fg[fig]
 p=use(fig,"历史制作 PDF",r["hpc_mother_pdf"],r["hpc_mother_sha256"])
 details.setdefault(fig,{})["pdf_versions"]={"archived":sha(p),"publication_reference_from_handoff":r["manuscript_ref_sha256"],"same":sha(p)==r["manuscript_ref_sha256"]}
csvout("case_scientific_checks.tsv",["figure","check","status","observed","evidence_logic"],results)
csvout("case_file_evidence.tsv",["figure","stage","relative_path","bytes","sha256_now","recorded_sha256","comparison"],refs)
(out/"case_evidence_details.json").write_text(json.dumps({"details":details,"errors":causes,"mismatches":[r for r in results if r[2]!="通过"],"file_hash_differences":[r for r in refs if r[-1]=="有差异"]},indent=2,ensure_ascii=False)+"\n")
print(json.dumps({"checks":len(results),"files":len(refs),"issues":[[r[0],r[1],r[3][:250]] for r in results if r[2]!="通过"],"errors":causes,"hash_disagreements":[r[2] for r in refs if r[-1]=="有差异"]},ensure_ascii=False),flush=True)
