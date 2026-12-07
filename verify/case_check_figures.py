import csv,gzip,hashlib,json,re,math,sys,time
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
import openpyxl,numpy as np
stage=Path(sys.argv[1]);pub=Path(sys.argv[2]) if len(sys.argv)>2 else stage/"supplied_manuscript";b=Path("scRareCell/paper_figures"); root=Path.cwd()
wbfile=pub/"data/CREST_Source_Data.xlsx";wb=openpyxl.load_workbook(wbfile,read_only=True,data_only=True)
sourcebook=Path("/home/liyang/BioJiaheWang/CREST_repository_audit/step01_20261207")
checks=[];errors={}
def cs(p):
 with (gzip.open(p,"rt",encoding="utf-8-sig",newline="") if Path(p).suffix==".gz" else open(p,encoding="utf-8-sig",newline="")) as f:return list(csv.DictReader(f))
def keynum(x):
 z=norm(x)
 if isinstance(z,float) and z.is_integer():return str(int(z))
 return str(z)
def norm(x):
 if x is None or isinstance(x,str) and x.strip().lower() in ("","na","nan"):return None
 if isinstance(x,(bool,np.bool_)) or isinstance(x,str) and x.strip().lower() in ("true","false"):return float(x is True or str(x).lower()=="true")
 try:
  z=float(x)
  if np.isnan(z):return None
  return z
 except (TypeError,ValueError):return str(x)
def match(a,b):
 x=norm(a);y=norm(b)
 if isinstance(x,float) and isinstance(y,float):return math.isclose(x,y,rel_tol=2e-6,abs_tol=1e-11)
 return x==y
def ik(r,keys):return tuple(keynum(r[k]) for k in keys)
def index(rows,keys):
 x={ik(r,keys):r for r in rows}
 if len(x)!=len(rows):raise ValueError("duplicate source keys "+str(keys))
 return x
def blocks(name,start=0,stop=None):
 it=wb[name].iter_rows(min_row=5,values_only=True); headers=list(next(it))[start:stop]
 for row in it:
  piece=row[start:stop]
  yield {k:v for k,v in zip(headers,piece) if k}
def cmp(sheet,ref,keys,fields,source,scope,table=None,allow_subset=False):
 # Compare a bounded block of spreadsheet rows to a one-to-one archival table, including any missing or extra IDs.
 idx=index(ref,keys); seen=set();missing=0;bad=0;units=0;n=0; examples=[]
 for row in (blocks(sheet) if table is None else table):
  if not row or row.get(keys[0]) is None:break
  n+=1; key=ik(row,keys)
  if key not in idx or key in seen:
   missing+=1
   if len(examples)<2:examples.append([list(key),"unmatched/duplicate key"])
   continue
  seen.add(key);src=idx[key]
  for f in fields:
   units+=1
   if not match(row.get(f),src[f]):
    bad+=1
    if len(examples)<3:examples.append([list(key),f,str(row.get(f))[:45],str(src[f])[:45]])
 extra=0 if allow_subset else len(idx)-len(seen)
 checks.append(dict(sheet=sheet,status="一致" if missing+bad+extra==0 and n>0 else "需核",rows=n,compared_values=units,missing_or_duplicate=missing,additional_source=extra,value_differences=bad,compared_fields=','.join(keys+fields),source=str(source),scope=scope,examples=examples))
def add(sheet,observed,ok,source,scope):
 checks.append(dict(sheet=sheet,status="一致" if ok else "需核",rows=observed.get("rows",0),compared_values=observed.get("compared",0),missing_or_duplicate=0,additional_source=0,value_differences=0 if ok else 1,compared_fields="",source=str(source),scope=scope,examples=observed))
def rect(path,row="gene",col="cluster",value="value",rowname=""):
 return [{row:r[rowname],col:k,value:v} for r in cs(path) for k,v in r.items() if k!=rowname]
def fixed(n,g):
 import itertools
 return itertools.islice(g,n)
def make(label,fn):
 try:fn()
 except Exception:
  import traceback
  errors[label]=traceback.format_exc()
  print(label,errors[label].splitlines()[-1],flush=True)
 else: print(label,"done",len(checks),flush=True)
def f4():
 d=b/"Figure4_pancreas"; q=next(d.glob("runs/reference_style_v3/*/source_data")); a=d/"final_CREST/run_v84_crest/source_data"; coordp=q/"cell_coordinates_and_labels.csv.gz";co=cs(coordp)
 for panel,fields in [('a',['reference','tSNE1','tSNE2']),('b',['reference','true_rare','tSNE1','tSNE2']),('c',['predicted_label','is_rare_pred','alias','tSNE1','tSNE2'])]:cmp("Fig. 4"+panel,co,["cell_id"],fields,coordp,"逐细胞主数据块；空别名和终稿 NA 同作缺失。")
 exp=q/"expression_for_figure.npz"; mat=np.load(exp,allow_pickle=True); genes=mat["marker_genes"].astype(str).tolist()
 rows=[{"cell_id":k,**dict(zip(genes,row))} for k,row in zip(mat["cell_id"].astype(str),mat["marker_X"])]
 cmp("Fig. 4d",rows,["cell_id"],genes,exp,"主数据块 32 个标志基因表达。")
 heat=cs(q/"heatmap_cell_order.csv"); genes=mat["heat_genes"].astype(str).tolist()
 rows=[{**r,**dict(zip(genes,row))} for r,row in zip(heat,mat["heat"].T)];cmp("Fig. 4e",rows,["cell_id"],["group"]+genes,exp,"按冻结 heatmap_cell_order.csv 的细胞 ID 和分组匹配 16 个基因。")
 sc=next(d.glob("runs/story_extension_v4/*/source_data/beta_program_scores.csv"));cmp("Fig. 4f",cs(sc),["cell_id"],["group","Beta identity","UPR support"],sc,"全部逐细胞程序分数。")
 p=a/"pathway_display_mapping.csv";rows=cs(p);cmp("Fig. 4g",rows,["direction","library","term"],["overlap","set_size","query_size","fold_enrichment","p","overlap_genes","q","n_representative_hits"],p,"八条通路的身份、富集统计及贡献基因；版式上的 display_label 单独处理。")
 p=a/"pathway_DE_hit_log2FC.csv"; rows=cs(p);gene=list(rows[0])[1:]
 # Up/down source annotations changed display labels for two OXPHOS terms. Link rows via the ordered direction/library/term in final 4g.
 gs=[r for r in blocks("Fig. 4g") if r.get("term")];mapping={r["display_label"]:next(x["display_label"] for x in gs if x["term"]==r["term"] and x["library"]==r["library"]) for r in cs(a/"pathway_display_mapping.csv")}
 for r in rows:r["display_label"]=mapping[r["display_label"]]
 cmp("Fig. 4h",rows,["display_label"],gene,p,"按 4g 的 term 和 library 映射历史/终稿展示名后，逐一核对 24 个贡献基因及缺失值。")
def f5a():
 d=b/"Figure5_kidney"; nd=d/"author_sources/Xuanyuan_all6stages_extracted";secs=["ShamR","Hour4R","Hour12R","Day2R","Day14R","Week6R"];rd=[]
 for sec in secs:
  rd.append(iter(cs(nd/("kidney_"+sec+"_obs.csv"))))
 it=wb["Fig. 5a"].iter_rows(min_row=6,max_row=5+max(len_.__length_hint__() for len_ in rd),values_only=True);counts=Counter();bad=0;keys=["cell_id","section","x","y","reference"];more=0;sample=[]
 # The six independent raw source series are preserved in row order by the manuscript workbook.
 for wsrow in it:
  for i,sec in enumerate(secs):
   o=i*7+1;val=wsrow[o:o+6]
   if val[0] is None:continue
   raw=next(rd[i],None)
   if raw is None:bad+=1;continue
   counts[sec]+=1;fields=(raw[""],sec,raw["x_centroid"],raw["y_centroid"],raw["celltype_plot"])
   if not all(match(v,t) for v,t in zip((val[0],val[1],val[3],val[4],val[5]),fields)):
    bad+=1
    if len(sample)<2:sample.append([val[0],raw[""],val[5],raw["celltype_plot"]])
 for t in rd:more+=sum(1 for _ in t)
 add("Fig. 5a",{"rows":sum(counts.values()),"compared":5*sum(counts.values()),"section_counts":dict(counts),"different_rows":bad,"remaining_source":more,"sample":sample},not bad and not more and sum(counts.values())==660663,nd,"按六个切片的独立数据块，逐行比较细胞 ID、切片、x/y 及作者注释。")
def f5():
 d=b/"Figure5_kidney";sd=d/"drafts/Figure5_SAFE_F_BIG_v7/20261030_202127_49350/source_data"
 p=next(d.glob("drafts/Figure5_BEAUTIFIED_v4/20261030_014301_54493/source_data/panel_b_display_coordinates.csv.gz"))
 cmp("Fig. 5b",cs(p),["model_id"],["state","is_rare_pred","t-SNE1","t-SNE2"],p,"全部 PT 细胞的 t-SNE 及历史状态。")
 def group(s):return s.replace("C1$^{r}$","C1r")
 paper_genes=[x for x in blocks("Fig. 5c") if x.get("gene")];rs={}
 for name,k in [("B_mean_expression.csv","mean_expression"),("B_mean_expression_gene_z.csv","mean_expression_gene_z"),("B_detection_percent.csv","detected_percent")]:
  for r in rect(sd/name,"gene","group",k):
   g=next(x["gene"] for x in paper_genes if x["gene"].upper()==r["gene"].upper());c=group(r["group"]);rs.setdefault((g,c),{"gene":g,"group":c})[k]=r[k]
 cmp("Fig. 5c",list(rs.values()),["gene","group"],["mean_expression","mean_expression_gene_z","detected_percent"],sd,"三个制作版矩阵展开，鼠基因符号按终稿大小写，C1r 标记统一。")
 p=sd/"C_RNA_library_prevalence.csv"; src=cs(p); vals=[r for r in blocks("Fig. 5d") if r.get("library")]; recorded=[r for r in vals if r["value_origin"]=="reported_prevalence"]
 cmp("Fig. 5d",src,["library","cluster"],["stage","n_target","n_PT","percent"],p,"120 行原报告的五类状态丰度。",table=iter(recorded),allow_subset=True)
 groups=defaultdict(list)
 for x in src:groups[x["library"]].append(x)
 other=[]
 for k,values in groups.items():
  n=int(values[0]["n_PT"]); rem=n-sum(int(x["n_target"]) for x in values)
  other.append(dict(library=k,state="Other",stage=values[0]["stage"],n_target=rem,n_PT=n,percent=100*rem/n,value_origin="derived_complement_of_five_states"))
 cmp("Fig. 5d",other,["library","state"],["stage","n_target","n_PT","percent","value_origin"],p,"终稿 24 个 Other 的分子为该文库 PT 数减去五个状态之和。",table=(x for x in vals if x["state"]=="Other"))
 p=sd/"D_ALL_stable_candidates_percent.csv"; rs=rect(p,"cluster","library","percent","cluster");cmp("Fig. 5e",rs,["cluster","library"],["percent"],p,"制作版中的 14 簇 × 25 文库。")
 p=next(d.glob("analysis/C8_reference_calibration/*/Day14R_reference_calibrated_calls.csv.gz"));rows=cs(p); th=json.loads((p.parent/"calibration_rule.json").read_text())["threshold"]
 rs=[{"cell_id":r["cell_id"],"C8_score":r["score"],"mapped_PT_gate":r["PT_gate"],"Calibrated":r["Reference_calibrated"],"calibration_threshold":th} for r in rows]
 coords=cs(d/"author_sources/Xuanyuan_small_exact/Day14R_AUTHOR_EXACT_annotation_coordinates.csv.gz");coord={x["cell_id"]:x for x in coords}
 for x in rs:
  z=coord[x["cell_id"]];x["x_um"]=z["x_centroid"];x["y_um"]=z["y_centroid"];x["reference"]=z["celltype_plot"]
 cmp("Fig. 5f",rs,["cell_id"],["x_um","y_um","reference","C8_score","mapped_PT_gate","Calibrated","calibration_threshold"],p,"与作者的 Day14R 原始注释、坐标文件连接，核对主块中所有实测与派生字段。")
 p=sd/"F_calibrated_distance_enrichment.csv";r=cs(p);cmp("Fig. 5g",r,["section","category","inner_um","outer_um"],["distance_um","C8_percent","other_PT_percent","n_C8_anchors","n_other_anchors","enrichment","status"],p,"各切片、对象、环带及分母。")
def f6():
 d=next(b.glob("Figure6_proteomics/figures/*/layout_v14/run_05b58639e713/source_data_v13_unchanged"))
 p=d/"ALL_CELL_DISPLAY.csv"; allrows=cs(p);allidx={r["model_id"]:r for r in allrows}
 cmp("Fig. 6a",allrows,["model_id"],list(allrows[0])[1:],p,"全部细胞。")
 p=d/"B_ALL_CLUSTER_DOTS.csv";r=cs(p);cmp("Fig. 6b",r,["cluster","protein"],["n","observed_n","detection_fraction","mean_observed_protein_z"],p,"21 簇 × 20 蛋白。")
 p=d/"OBSERVED_CELL_MAD_VALUES.csv.gz";mad=cs(p);r=[{**allidx[x["model_id"]],**x} for x in mad]
 cmp("Fig. 6c",r,["model_id"],["axis1","axis2","Ucp1","Fabp4","Myh11","Tagln"],p,"主数据块。按细胞匹配坐标和实测丰度；缺失值独立于零。")
 gene=list(cs(d/"OBSERVED_MARKER_Z.csv.gz")[0])[1:];x=np.load(d/"D_OBSERVED_HEATMAP.npy");columns=cs(d/"D_COLUMN_ORDER.csv")
 rows=[{**c,**dict(zip(gene,x[:,i]))} for i,c in enumerate(columns) if c["model_id"] in allidx]
 cmp("Fig. 6d",rows,["display_column"],["model_id","source"]+gene,d/"D_OBSERVED_HEATMAP.npy","比较实际细胞列；纯版式间隔列在终稿数值表中省略。")
 cmp("Fig. 6e",r,["model_id"],["author_reference","predicted_cluster","technical_batch","Myh11","Tagln","Smtn","Vcl","Flna","Lrp1","Prss2","Lig3"],p,"C15 与六组 SMC 的逐细胞实测丰度；工作表仅展示对应细胞。",allow_subset=True)
 p=d/"F_ALL_MATCHED_EFFECTS.csv";r=cs(p);cmp("Fig. 6f",r,["batch","protein"],["matched_pairs","joint_observed","paired_cellMAD_delta","displayed"],p,"每批次、蛋白的直接配对与差值；联合观测数逐蛋白变化。")
def f7():
 d=b/"Figure7_spatial"; ds="XeniumPrime5K_MouseBrain_XOA300";v=d/"figures"/ds/"paper_v17_reference_contrast/run_3fb515934a25";v13=d/"figures"/ds/"spatial_story_v13/run_3b18efbf15b6"
 p=v13/"ALL_CELL_DISPLAY.csv.gz";geo={r["model_id"]:r for r in cs(p)};p=v/"PANEL_A_CELL_DISPLAY.csv.gz";out=[{**geo[r["model_id"]],**r,"CREST_cluster":r["cluster42"]} for r in cs(p)]
 cmp("Fig. 7a",out,["model_id"],["reference_group_q08","subclass_id","subclass_q","CREST_cluster","reference_Car3_highlight","reference_CHOR_highlight","source_cell_id","x_centroid","y_centroid"],p,"与历史空间坐标表按 model_id 一对一连接。")
 r=[{**x,"CREST_cluster":x["cluster42"]} for x in geo.values()]
 cols=["source_cell_id","x_centroid","y_centroid","CREST_cluster","reference_subclass","reference_group_q08"]
 cmp("Fig. 7b",r,["model_id"],cols,source=v13/"ALL_CELL_DISPLAY.csv.gz",scope="终稿 ROI 的成员坐标与分类；另对附带顶点逐行比较。",allow_subset=True)
 p=v13/"RNA_VALUES.csv.gz";rx={x["model_id"]:x for x in cs(p)}
 r=[{**x,"CREST_cluster":geo[k]["cluster42"]} for k,x in rx.items()]
 cmp("Fig. 7c",r,["model_id"],["CREST_cluster","Nr4a2","Folr1"],p,"主要逐细胞表达数据块。")
 m=0;nd=0;rowids=set()
 for x in blocks("Fig. 7d"):
  if x.get("model_id") is None:break
  k=x["model_id"];gn=x["gene"];nd+=1;rowids.add((k,x["ROI_target_cluster"],gn))
  m+=not all(match(x[a],u) for a,u in [("log_normalized_RNA",rx[k][gn]),("CREST_cluster",geo[k]["cluster42"]),("x_centroid",geo[k]["x_centroid"]),("y_centroid",geo[k]["y_centroid"])])
 add("Fig. 7d",{"rows":nd,"compared":4*nd,"different":m},nd>0 and not m and len(rowids)==nd,p,"核对终稿 ROI 内每个细胞/标志基因的表达、簇、坐标。")
 for letter,cl in [('e','25'),('f','27')]:
  p=v/("C"+cl+"_RNA_ROW_Z.csv");r=rect(p,"gene","cluster","row_z")
  cmp("Fig. 7"+letter,r,["gene","cluster"],["row_z"],p,"60 基因 × 29 簇的行标准化均值；色阶截断列属派生显示。")
 p=v/"ALL5006_CLUSTER_CORRELATION.csv";r=rect(p,"cluster_row","cluster_column","pearson_r","cluster");cmp("Fig. 7g",r,["cluster_row","cluster_column"],["pearson_r"],p,"29×29 全基因 Pearson 矩阵。")
 p=v/"EXTERNAL_50UM_FRACTIONS.csv";r=rect(p,"cluster","category","external_percent");cmp("Fig. 7h",r,["cluster","category"],["external_percent"],p,"该工作表第一组表块，两个中心群各 9 个外部邻域类别。")
 for rowno,filename,keys,sc in [(28,"PAIRED_NEAR_FAR_EFFECTS.csv",["cluster","category"],"18 个 q=0.8 配对近远效应"),(51,"PAIRED_NEAR_FAR_PER_CENTRE.csv.gz",["cluster","model_id","category"],"全部 5,589 个 q=0.8 近远中心/类别分数"),(5645,"EXTERNAL_50UM_CENTRE_COUNTS.csv.gz",["cluster","model_id"],"621 个逐中心外邻细胞数及各类型计数")]:
  p=v/filename;ref=cs(p);ref=[x for x in ref if "q" not in x or float(x["q"])==0.8];it=wb["Fig. 7h"].iter_rows(min_row=rowno,values_only=True);hdr=next(it);table=({k:val for k,val in zip(hdr,row) if k} for row in it);fields=[k for k in ref[0] if k not in keys];cmp("Fig. 7h",ref,keys,fields,p,sc,table=table)
def f8():
 d=next(b.glob("Figure8_clonal_fate/*/analysis/figure8_dense_v22/run_20261021_213824_104341/source_data"))
 for letter,file,keys in [('a','A_frozen_coordinates.csv.gz',['model_id']),('b','B_all16_programme_z.csv',['program']),('c','C_18_marker_profiles.csv',['state','gene']),('d','D_aligned_clones.csv.gz',['plot_column','barcode_lineage']),('e','E_unchanged_effects.csv',['metric','group']),('f','F_same_recovered_clones.csv',['arm','stage','group','program'])]:
  p=d/file;rows=cs(p)
  if letter=="b":
   for r in rows:r["program"]=r.pop("")
  fields=[k for k in rows[0] if k not in keys]
  cmp("Fig. 8"+letter,rows,keys,fields,p,"按表内主键对照 v22 记录的全部共有原始字段；附加展示/支持表块另算。",table=fixed(len(rows),blocks("Fig. 8"+letter)))
def supp():
 d=b/"Supplementary";p=next(d.glob("runs/SF05E_NATIVE_CONFIRM5/*/evaluations/*/ALL_METRICS.csv"));raw=cs(p);naming={'FULL':'Full CREST','NO_PRUNING':'Without weight pruning','NO_MIX':'Without group mixing'}
 truth=[{**r,"repeat":int(r["seed"])-41,"arm":naming[r["arm"]]} for r in raw]
 cand=list(blocks("Supp. Fig. 3",8)); print("S3 names",sorted({str(x.get("arm")) for x in cand}),flush=True)
 # Normalize display wording only after checking actual labels.
 for row in truth:
  if row["arm"]==naming["NO_MIX"]:
   vals=[x["arm"] for x in cand if x.get("arm") and "mix" in x["arm"].lower()]
   if len(set(vals))==1:row["arm"]=vals[0]
 cmp("Supp. Fig. 3",truth,["dataset","repeat","arm"],["F1","MCC","Precision","NMI","ARI"],p,"正式工作表右块 45 个计算记录，种子 42/43/44 对应 1/2/3。",table=iter(cand))
 p2=p.parent/"EQUAL_DATASET_PAIRED_EFFECTS.csv";r=cs(p2);valid={"F1","MCC","Precision","NMI","ARI"}; armname={v['arm']:next(x['arm'] for x in truth if x['dataset']==v['dataset'] and x['repeat']==int(v['seed'])-41 and (x['F1']==v['F1'] and x['MCC']==v['MCC'])) for v in raw}
 r=[{"ablated_arm":armname[x["removed_arm"]],"metric":x["metric"],"difference_x100":100*float(x["mean_delta"])} for x in r if x["metric"] in valid]
 cmp("Supp. Fig. 3",r,["metric","ablated_arm"],["difference_x100"],p2,"左块十根柱高。",table=blocks("Supp. Fig. 3",0,7))
 p=d/"figures/matched_input_leiden/source_data/scores_by_seed.csv";r=cs(p)
 for x in r:x["repeat"]=int(x["seed"])-41
 methodnames={x["method"] for x in blocks("S4 matched runs") if x.get("dataset")}
 print("S4 method names",methodnames,flush=True)
 for x in r:
  if x["method"]=="Leiden" and "Leiden" not in methodnames:x["method"]=next(y for y in methodnames if "leiden" in y.lower())
 fields=["macro_type_f1","n_rare_types","Precision","Recall","F1","MCC","TP","FP","FN","TN","NMI","ARI"]
 cmp("S4 matched runs",r,["dataset","repeat","method","resolution"],fields,p,"30 组输入 ×9，正式工作表全部检测、分区和逐类型指标；排除展示名变更。")
 for letter,field in zip("abcdefg",["F1","Precision","MCC","FP","NMI","ARI","Recall"]):
  sheet="Supp. Fig. 4"+letter;per=defaultdict(list);means=defaultdict(list)
  for x in r:per[x["dataset"],x["method"],x["resolution"]].append(float(x[field]))
  out=[]
  for (ds,method,res),vs in per.items():out.append({"dataset":ds,"method":method,"resolution":res,field:mean(vs)});means[(method,res)].append(mean(vs))
  agg=[{"method":m,"resolution":z,field:mean(vs),"FP_in_thousands":mean(vs)/1000} for (m,z),vs in means.items()]
  start=5 if field=="FP" else 4
  cmp(sheet,agg,["method","resolution"],[field]+(["FP_in_thousands"] if field=="FP" else []),p,"左块数据集等权均值；FP 同时验证千为单位。",table=blocks(sheet,0,start-1))
  cmp(sheet,out,["dataset","method","resolution"],[field],p,"右块各数据集三次重复的均值。",table=blocks(sheet,start))
 out=[]
 for ds in sorted({x['dataset'] for x in r}):
  av=defaultdict(list)
  for x in r:
   if x['dataset']==ds:av[x['method'],x['resolution']].append(float(x['F1']))
  k=max((k for k in av if k[1]),key=lambda k:mean(av[k]))
  out.append({'dataset':ds,'best_F1_resolution':k[1],'Leiden_best_mean_F1':mean(av[k]),'CREST_mean_F1':mean(av['CREST',''])})
 cmp("Supp. Fig. 4h",out,["dataset"],["best_F1_resolution","Leiden_best_mean_F1","CREST_mean_F1"],p,"每个数据集的最佳单分辨率与相应 F1。")
def roi():
 d=next(b.glob("Figure7_spatial/sources/*/raw"));pname="Fig. 7b"
 wbrows=[x for x in blocks(pname) if x.get("model_id") is not None]
 wbids={x["source_cell_id"] for x in wbrows if str(x["source_cell_id"]).endswith("-1")}
 for f in ["cell_boundaries","nucleus_boundaries"]:
  src=d/(f+".csv.gz");dest=next((pub/"data").rglob("Figure7b_"+f+".csv.gz"));by=defaultdict(list)
  for r in cs(dest):by[r["cell_id"]].append((r["vertex_x"],r["vertex_y"],r["label_id"]))
  step=Counter();diff=0;raw_members=set();multi=defaultdict(set)
  with gzip.open(src,"rt") as fh:
   for r in csv.DictReader(fh):
    k=r["cell_id"]
    if k in wbids:raw_members.add(k);multi[k].add(r["label_id"])
    if k not in by:continue
    i=step[k];step[k]+=1
    val=(r["vertex_x"],r["vertex_y"],r["label_id"])
    if i>=len(by[k]) or any(not match(a,b) for a,b in zip(val,by[k][i])):diff+=1
  missing=sum(abs(step[k]-len(v)) for k,v in by.items())
  add(pname,{"rows":sum(map(len,by.values())),"compared":3*sum(map(len,by.values())),"unique_cells":len(by),"bad_points":diff,"length_difference":missing,"not_in_panel_roi":len(set(by)-wbids),"raw_ROI_members_absent_from_supplied":len(raw_members-set(by)),"supplied_cells_with_multiple_label_ids":sum(len(v)>1 for v in multi.values())},diff==missing==0 and not (set(by)-wbids) and set(by)==raw_members,src,"用户原稿的 "+dest.name+" 与 Xenium 原始多边形逐细胞与顶点顺序核对；另核对此 ROI 在原始文件有多边形的所有细胞。")
for l,fn in [("F4",f4),("F5a",f5a),("F5",f5),("F6",f6),("F7",f7),("F8",f8),("S3S4",supp),("ROI",roi)]:make(l,fn)
wb.close()
with (stage/"case_publication_checks.tsv").open("w",newline="") as f:
 fields=["sheet","status","rows","compared_values","missing_or_duplicate","additional_source","value_differences","compared_fields","source","scope","examples"];w=csv.DictWriter(f,fields,delimiter="\t",lineterminator="\n");w.writeheader()
 for row in checks:w.writerow({**row,"examples":json.dumps(row["examples"],ensure_ascii=False)})
(stage/"case_publication_issues.json").write_text(json.dumps({"errors":errors,"scientific_discrepancies":[x for x in checks if x["status"]!="一致"]},ensure_ascii=False,indent=2)+"\n")
print("TOTAL",len(checks),len({r["sheet"] for r in checks}),"errors",errors,"mismatches",[(r["sheet"],r["examples"] if not isinstance(r["examples"],list) else r["examples"][:1]) for r in checks if r["status"]!="一致"])
