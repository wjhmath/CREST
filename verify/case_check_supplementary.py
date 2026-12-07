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
swb=openpyxl.load_workbook(pub/"data/CREST_Supplementary_Data.xlsx",read_only=True,data_only=True)
d4=b/"Figure4_pancreas";v4=next(d4.glob("runs/story_extension_v4/*/source_data"));v84=d4/"final_CREST/run_v84_crest/source_data";v5=next((b/"Figure5_kidney").glob("runs/GSE207020_replication_v1/*/posthoc_replication_v2/source_data"));v6=next((b/"Figure6_proteomics").glob("figures/*/layout_v14/run_05b58639e713/source_data_v13_unchanged"));v7=next((b/"Figure7_spatial").glob("figures/*/paper_v17_reference_contrast/run_3fb515934a25"));v8=next((b/"Figure8_clonal_fate").glob("*/analysis/figure8_dense_v22/run_20261021_213824_104341/source_data"));v81=next((b/"Figure8_clonal_fate").glob("*/analysis/figure8_biology_v21/run_20261021_203351_80074/source_data"))
refs={4:(v4/"R12_vs_other_beta_DE.csv",["gene"]),5:(v4/"ORA_all_terms.csv",["direction","library","term"]),6:(v84/"UPR_leave_one_gene_out.csv",["omitted_gene"]),7:(v6/"F_ALL_MATCHED_EFFECTS.csv",["batch","protein"]),8:(v6/"F_FROZEN_MATCHED_PAIRS.csv",["target_id","control_id"]),9:(v5/"GSE207020_rare_group_characterization.csv",["cluster"]),10:(v5/"frozen_GSE139107_state_signatures.csv",["state","gene","direction"]),11:(v7/"C25_ALL_GENE_EFFECTS.csv.gz",["target","gene"]),12:(v7/"previous_source_data/v13_source_data/ALL_GENE_EFFECT_DETECTION.csv.gz",["target","control","gene"]),13:(v7/"PAIRED_NEAR_FAR_EFFECTS.csv",["cluster","q","category"]),14:(v8.parent/"GENE_SETS_UNCHANGED.json",["program","membership_order","gene"]),15:(v8/"SUPP_GENE_COVERAGE.csv",["program"]),16:(v81/"GENE_UNIVERSE.csv.gz",["feature_id"]),17:(v8/"SUPP_FOCUS_PROGRAMMES_AND_MARKER_EXCLUSION.csv",["state"]),18:(v81/"PROGRAMMES_BY_LIBRARY.csv",["library","state"]),19:(v8/"SUPP_PROGRAMME_QC_CORRELATIONS.csv",["program","QC"]),20:(v81/"ALL16_STATE_PROGRAMMES.csv",["state"])}
def reconciliation(i):
 sheet="Supp. Data "+str(i);tab=swb[sheet];it=tab.iter_rows(min_row=2,values_only=True);h=[x for x in next(it) if x];table=[{k:v for k,v in zip(h,r)} for r in it];p,keys=refs[i]; extra="";source=str(p)
 if i==14:
  rows=[{**r,"gene":g,"membership_order":j} for r in json.loads(p.read_text()) for j,g in enumerate(r["genes"],1)]
 elif i==11:
  rows=[{**r,"target":n} for n in ("25","27") for r in cs(v7/("C"+n+"_ALL_GENE_EFFECTS.csv.gz"))];source=str(v7)+"/C{25,27}_ALL_GENE_EFFECTS.csv.gz"
 else:rows=cs(p)
 if i==8:rows=[r for r in rows if str(r["cluster"])=="15"]
 if i==10:
  disp={r["gene"].upper():r["gene"] for r in table}
  for r in rows:r["gene"]=disp.get(r["gene"].upper(),r["gene"])
  extra="历史文件使用大写基因符号，按终稿的小鼠符号忽略大小写匹配。"
 if i==11:
  target_name=next(q for q in h if q not in ("gene","delta","detection"));keys[0]=target_name
  for r in rows:r[target_name]=r["target"]
 cmp(sheet,rows,keys,[k for k in h if k not in keys],source,"终稿补充数据全部主键与字段。"+extra,table=iter(table))
for i in refs:make("SD"+str(i),lambda:reconciliation(i))
with (stage/"case_supplementary_checks.tsv").open("w") as f:
 fields=list(checks[0]);w=csv.DictWriter(f,fieldnames=fields,delimiter="\t",lineterminator="\n");w.writeheader()
 for r in checks:w.writerow({**r,"examples":json.dumps(r["examples"],ensure_ascii=False)})
(stage/"case_supplementary_issues.json").write_text(json.dumps({"errors":errors,"differing_checks":[x for x in checks if x["status"]!="一致"]},ensure_ascii=False,indent=2)+"\n")
print("TOTAL",len(checks),"errors",errors,"mismatches",[(r["sheet"],r["missing_or_duplicate"],r["additional_source"],r["examples"][:4]) for r in checks if r["status"]!="一致"])
