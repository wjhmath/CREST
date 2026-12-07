import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

repo = Path(sys.argv[1])
audit = repo.parent
project = audit.parent / "RARECELL"
trace = audit / "final_trace_20261207"
first = audit / "step01_20261207"
paper = Path("scRareCell/paper_figures")
supp = paper / "Supplementary"

def read(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def save(name,rows):
    with (repo/name).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

for name in (
    "case_check_scientific","case_check_figures","case_check_supplementary",
    "real_check_source","real_check_critical_pairs","real_check_publication",
):
    shutil.copyfile(trace/f"{name}.py",repo/"verify"/f"{name}.py")

figures = read(trace/"experiment_to_publication.tsv")
groups = {"F1":"fingerprints","F2":"sim","F3":"real","S1":"real","S2":"real"}
for row in figures:
    row["check_group"] = groups.get(row["figure"], "cases")
save("figures.tsv",figures)

def sha(path):
    with path.open("rb") as f:
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b""):
            digest.update(block)
    return digest.hexdigest()

evidence = {}
def remember(path,digest,provenance):
    if not digest:
        return
    path = str(path)
    if path in evidence and evidence[path][0]!=digest:
        raise ValueError(f"conflicting source evidence {path}")
    evidence[path] = (digest,provenance)
for r in read(trace/"case_file_evidence.tsv"):
    if r["comparison"]=="一致":
        remember(r["relative_path"],r["recorded_sha256"],"与历史运行清单指纹相同")
    elif r["sha256_now"]:
        remember(r["relative_path"],r["sha256_now"],"与第一步现场核验指纹相同")
for r in read(trace/"code_versions.tsv"):
    if r["identity"]=="MATCH":
        remember(r["checked_file"],r["recorded_sha256"],"与第一步所列历史记录指纹相同")
sim=json.loads((trace/"sim_validation.json").read_text(encoding="utf-8"))
for p,h in sim["fingerprints"].items():
    remember(p,h,"与 MAIN6 冻结运行追溯中的现场指纹相同")
case8=json.loads((trace/"primary_version_validation.json").read_text(encoding="utf-8"))
remember(Path(case8["f8_verified_clean_path"]).relative_to(project),case8["f8_original_expected"],"与 10 月源码记录及 11 月留档指纹相同")
benchmark=json.loads((trace/"real_summary.json").read_text(encoding="utf-8"))
remember(benchmark["source_script"],benchmark["source_script_sha256"],"SF02 运行实际保留的 SCRIPT_USED.py 指纹")
remember(benchmark["frozen_manifest"],benchmark["frozen_manifest_sha256"],"与 SF02 留档指纹相同")

source_rows=[]
placements=set()
def place(figure,filename,role):
    relative = str(filename)
    key = (figure, relative)
    if key in placements:
        raise ValueError(f"duplicate code placement {key}")
    placements.add(key)
    src = project/relative
    if not src.is_file() or src.suffix.lower() not in {".py",".r",".sh"} or src.stat().st_size > 3*1024*1024:
        raise ValueError(f"unexpected source path {src}")
    archive_path = Path("historical")/relative
    dest = repo/archive_path
    digest, provenance = evidence.get(relative, ("","按第一步路径选入并记录现场指纹"))
    current = sha(src)
    if digest and current!=digest:
        raise ValueError(f"source version changed {src}")
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
    if sha(dest)!=current:
        raise ValueError(f"source snapshot corrupted {dest}")
    source_rows.append(dict(figure=figure, archive_path=str(archive_path),project_path=relative,
                            role=role,provenance=provenance,sha256=current))

core=json.loads((trace/"code_version_evidence.json").read_text(encoding="utf-8"))["core_worktree_sha256"]
for p,h in sorted(core.items()):
    remember(p,h,"八个核心模块的工作树及备份指纹记录")
    place("F1",p,"CREST 核心方法历史源码")
fig2=paper/"Figure2_simulation"
sim_freeze=fig2/"frozen/20260529_simulated2_68k_v7_MAIN6_final/scripts"
place("F2","process/process_68kPBMC_scvelo.py","68k PBMC 原矩阵预处理")
for basename, role in (
    ("generate_simulated_data_68k__USED_FOR_simulated2_68k_v7__20260529.py","冻结模拟生成器"),
    ("compute_simulated2_68k_v7_clustering_with_CAA.py","历史分区评分"),
    ("summarize_simulated2_68k_v7_results.py","历史检测汇总"),
):
    place("F2",sim_freeze/basename,role)
place("F2",fig2/"scripts/plot_figure2_final_v5_CREST_11methods.py","旧 v5 绘图，保留旧计算口径")
fig3=paper/"Figure3_real"
place("F3",fig3/"revisions/scripts/figure3_sca_science_v9_verified.py","历史指标与面板来源")
place("F3",fig3/"revisions/Figure3_move_a_only_v12_20261103_012647_503325/SCRIPT_USED.py","历史 v12 排版候选")
for r in read(trace/"real_datasets.tsv"):
    for p in r["source_scripts"].split(" | "):
        if p and "/" in p and p not in [s for f,s in placements if f=="F3"]:
            place("F3",p,"真实基准预处理来源，个别输入的更早生产步骤见真实基准报告")
for figure in ("F3","S1","S2"):
    place(figure,benchmark["source_script"],"SF02 历史逐细胞对齐及汇总")
place("S1",supp/"runs/SF01/20261101_200731_808693_SF01_real_detection_v1/SCRIPT_USED.py","SF01 历史真实指标汇总")
for figure in ("S1","S2","S4"):
    place(figure,supp/"scripts/supplementary_current/si_figures.py","现场旧补图绘制入口")
fig5=paper/"Figure5_kidney/drafts/Figure5_BIOLOGY_FIXED_v8/20261008_013542_76459"
for suffix, digest in (
    ("audit/base_v7_used.py","84856a1a6267839374d65e3693e346a8238b38553c1eb61f85a8341fdc1f5698"),
    ("render_story_fixed_v8.py","67beaee994bf70a1da38b033ae6e97500d2b5c2fd0032502343d9d7e6b9c0061"),
):
    p=fig5/suffix
    remember(p,digest,"F5 v7 渲染审计中的原读取器指纹")
    place("F5",p,"肾损伤历史图版的渲染依赖")
for r in read(trace/"case_file_evidence.tsv"):
    figure,p,role=r["figure"],r["relative_path"],r["stage"]
    if Path(p).suffix.lower() not in {".py",".r",".sh"} or role in {"历史锁定的核心","运行锁定的核心","原指令中的核心程序","适配日志中的核心指纹","F4 运行的核心指纹","core_sha256"}:
        continue
    if (figure,p) in placements or p.endswith("SOURCE_v22.py") or p.endswith("figure8_fetch_official.py"):
        continue
    if p.endswith("Figure6_proteomics/figures/Marfan_Aorta/layout_v14/run_05b58639e713/render_source.py"):
        remember(p,"9164e4992641b9953e95eb2260f94f2791224809b1de47994708c2bfa93b146b","v14 原运行 MANIFEST 指纹匹配，保存的图与终稿同字节")
    if p.endswith("Figure7_spatial/figures/XeniumPrime5K_MouseBrain_XOA300/paper_v17_reference_contrast/run_3fb515934a25/render_source.py"):
        remember(p,"4f62296e082a33242c02c4b6e89d6192e9804aff249f0dd8efaa6133c8dffc50","v17 原运行 MANIFEST 指纹匹配，适用历史图版")
    place(figure,p,role)
for r in read(trace/"code_versions.tsv"):
    p=r["checked_file"]
    if r["workflow"] not in {"S3","S4"} or r["identity"]!="MATCH" or Path(p).suffix!=".py":
        continue
    if (r["workflow"],p) not in placements and p not in core:
        place(r["workflow"],p,"历史补图统计或制图来源")
ranking = {r["figure"]:i for i,r in enumerate(figures)}
source_rows.sort(key=lambda r:(ranking[r["figure"]],r["project_path"]))
assert {r["figure"] for r in source_rows}==set(ranking)
save("figure_sources.tsv",source_rows)

result_rows=[]
seen=set()
def use(figure,filename,role):
    p = Path(filename)
    path = project/p
    if not path.exists():
        raise ValueError(f"missing saved reference {path}")
    if (figure,p) not in seen:
        seen.add((figure,p))
        result_rows.append(dict(figure=figure,project_path=str(p),role=role,sha256=sha(path) if path.is_file() else ""))
for r in read(first/"result_lineage.tsv"):
    if r["id"] not in ranking:
        continue
    for field,role in (
        ("saved_input_or_prediction","既有输入或预测"),
        ("saved_intermediate_or_statistic","既有中间表或统计量"),
        ("saved_result_or_historical_figure","历史结果或制作图"),
    ):
        for p in r[field].split(" | "):
            if p:
                use(r["id"],p,role)
retina=fig3/"tables/Figure3B_Retina_UMAP_vs_tSNE/Retina_UMAP_tSNE_plot_coordinates.csv"
use("F3",retina,"终稿视网膜采用的坐标表")
use("F2","data/chuli/68kPBMC.h5ad","模拟基准的既有父矩阵")
for figure in ("F3","S1","S2"):
    use(figure,benchmark["frozen_manifest"],"SF02 预测与结果文件的冻结指纹")
result_rows.sort(key=lambda r:(ranking[r["figure"]],r["project_path"]))
save("figure_results.tsv",result_rows)
print(len(source_rows),"code placements",len({r["archive_path"] for r in source_rows}),"distinct code files",len(result_rows),"result references")
