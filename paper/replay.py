"""Draw and verify the CREST experimental figures from frozen inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

PAPER_CODE = Path(__file__).resolve().parent
REPO = PAPER_CODE.parent
FROZEN_PAPER = Path("CREST_repository_audit/final_trace_20261207")
FROZEN_REDRAWS = Path("CREST_repository_audit/step03_figure_reproduction_20261208")
ENV=Path(sys.prefix).resolve()
MANIFESTS = PAPER_CODE / "manifests"
PACKAGES=("numpy", "pandas", "matplotlib", "PIL", "fitz", "openpyxl", "scipy", "h5py")
ENV_VARIABLES={"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","MPLBACKEND":"Agg"}
SUCCESS_OPEN=re.compile(r' (?:open|openat)\(.*\)\s+=\s+\d+<(/[^>]+)>')
EXECUTED=re.compile(r'\bexecve\("([^"]+)".*\)\s+=\s+0')
FIGURE_LOCK_FIELDS=("figure","path","sha256","role","evidence")

def digest(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            d.update(block)
    return d.hexdigest()

def rows(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f,delimiter="\t"))

def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def repository_file(relative):
    path=(REPO/relative).resolve()
    if REPO not in path.parents:
        raise ValueError(f"Path is outside the repository: {relative}")
    return path

def frozen_file(relative, data_root):
    path=(data_root/relative).resolve()
    if data_root not in path.parents:
        raise ValueError(f"Path is outside the frozen data root: {relative}")
    return path

def figure_rows():
    return {row["figure"]:row for row in rows(MANIFESTS / "figures.tsv")}

def environment(folder):
    cache=folder/"env_cache"
    cache.mkdir(exist_ok=True)
    os.environ.update(MPLCONFIGDIR=str(cache),MPLBACKEND="Agg")
    modules={}
    for key in PACKAGES:
        module=importlib.import_module(key)
        version=getattr(module,"__version__",None) or getattr(module,"VersionBind",None)
        modules[key]={"version":version,"loaded_from":Path(module.__file__).relative_to(ENV).as_posix()}
    from matplotlib import font_manager
    fonts={}
    for name,weight in (("Liberation Sans","normal"),("Liberation Sans","bold"),("Liberation Sans","italic"),
                        ("DejaVu Sans","normal")):
        font=Path(font_manager.findfont(font_manager.FontProperties(family=name,weight=weight if weight!="italic" else "normal",
                                     style="italic" if weight=="italic" else "normal"),fallback_to_default=False))
        fonts[name+" "+weight]={"name":font.name,"sha256":digest(font)}
    poppler=subprocess.run(["pdftoppm","-v"],capture_output=True,text=True,check=True).stderr.splitlines()[0]
    strace=subprocess.check_output(["strace","-V"],text=True).splitlines()[0]
    executable=Path(sys.executable)
    canonical=ENV/"bin/python"
    if canonical.is_file() and canonical.samefile(executable):
        executable=canonical
    return {
        "python_executable":executable.relative_to(ENV).as_posix(),"python":platform.python_version(),
        "architecture":platform.machine(),"matplotlib_mode":"Agg","libraries":modules,
        "freetype":importlib.import_module("matplotlib.ft2font").__freetype_version__,
        "fonts":fonts,"tools":{"pdftoppm":poppler,"strace":strace},"thread_limits":ENV_VARIABLES,
    }

def commit_id():
    return subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip()

def same_pdf_objects(first,second):
    import fitz
    with fitz.open(first) as old, fitz.open(second) as new:
        if old.page_count!=new.page_count or old.xref_length()!=new.xref_length():
            return False
        omit=[]
        for doc in (old,new):
            kind,value=doc.xref_get_key(-1,"Info")
            omit.append(int(value.split()[0]) if kind=="xref" else None)
        if omit[0]!=omit[1]:
            return False
        for ref in range(1,old.xref_length()):
            if ref==omit[0]:
                continue
            if old.xref_object(ref,compressed=True)!=new.xref_object(ref,compressed=True):
                return False
            if old.xref_stream_raw(ref)!=new.xref_stream_raw(ref):
                return False
        return True

def render_hashes(path):
    import fitz
    with fitz.open(path) as doc:
        return [hashlib.sha256(page.get_pixmap(dpi=144,alpha=False).samples).hexdigest() for page in doc]

def observe(trace, data_root):
    loader_roots = (data_root / "RARECELL", data_root / FROZEN_PAPER, data_root / FROZEN_REDRAWS)
    files=set()
    programs=set()
    with trace.open(encoding="utf-8",errors="replace") as f:
        for line in f:
            opening=SUCCESS_OPEN.search(line)
            if opening:
                path=Path(opening.group(1))
                if any(root in path.parents for root in loader_roots) and ENV not in path.parents and path.is_file():
                    relative=path.relative_to(data_root)
                    # Fontconfig also indexes fonts of other installed environments.
                    # Active font files are pinned in environment.json.
                    font_scan=relative.parts[:3]==("RARECELL","benchmark","envs") and (
                        "fonts" in relative.parts or "fontconfig" in relative.parts)
                    if not font_scan:
                        files.add(relative.as_posix())
            executed=EXECUTED.search(line)
            if executed:
                programs.add(executed.group(1))
    return sorted(files),sorted(programs)

def draw_one(figure, row, destination, data_root):
    directory=destination/figure
    logpath=destination/f"{figure}.log"
    trace=destination/f"{figure}.strace"
    control=destination/"runtime"/figure
    control.mkdir(parents=True)
    for name in ("mpl","cache","tmp"):
        (control/name).mkdir()
    env=dict(os.environ,**ENV_VARIABLES,PATH="/usr/bin:/bin",CREST_FINAL_REPO=str(REPO),CREST_DRAW_RUN=str(destination),
             CREST_DATA_ROOT=str(data_root),
             MPLCONFIGDIR=str(control/"mpl"),XDG_CACHE_HOME=str(control/"cache"),TMPDIR=str(control/"tmp"))
    entry = repository_file(row["entry"])
    invocation = row["invocation"]
    if invocation == "script_directory":
        directory.mkdir()
        script = directory / entry.name
        arguments = []
    else:
        staged_entry = destination / f".entry_{figure}"
        staged_entry.mkdir()
        script = staged_entry / entry.name
        if invocation == "terminal_directory":
            directory.mkdir()
            arguments = [str(directory / "terminal_run")]
        elif invocation in ("new_output", "existing_output"):
            if invocation == "existing_output":
                directory.mkdir()
            arguments = ["--out", str(directory)]
        else:
            raise ValueError(f"Unknown invocation mode for {figure}: {invocation}")
    shutil.copyfile(entry, script)
    command=["strace","-f","-y","-s","4096","-e","trace=open,openat,creat,execve",
             "-o",str(trace),sys.executable,"-I","-B",str(PAPER_CODE / "renderer_worker.py"),str(script),*arguments]
    # The original validated archive includes an optional legacy-path adapter.
    # Apply it to the renderer only so the trace records actual file locations.
    library=env.get("CREST_RELOCATION_LIBRARY")
    if library and not env.get("CREST_LEGACY_DATA_ROOT"):
        raise ValueError("Set CREST_LEGACY_DATA_ROOT when using the relocation library.")
    if library:
        library_path=Path(library).expanduser().resolve(strict=True)
        runtime={
            "CREST_RESTORE_BASE":str(data_root),
            "CREST_RUNTIME_ROOT":str(ENV),
            "LD_PRELOAD":str(library_path),
        }
        for key,value in runtime.items():
            command[1:1]=["-E",f"{key}={value}"]
    with logpath.open("w",encoding="utf-8") as log:
        status=subprocess.run(command,env=env,cwd=destination,stdout=log,stderr=subprocess.STDOUT)
    result=directory/row["declared_output"]
    if status.returncode or not result.is_file():
        raise RuntimeError(f"Could not render {figure}. See {logpath}")
    if result.parent!=directory:
        result=Path(shutil.copyfile(result,directory/"reproduced.pdf"))
    opened, programs=observe(trace, data_root)
    record={"figure":figure,"output":str(result.relative_to(destination)),
            "sha256":digest(result),"observed_frozen_reads":opened,"executables":programs}
    save_json(directory/"run_files.json",record)
    print(f"Rendered {figure}: {result.relative_to(destination)}",flush=True)
    return record

def verify_one(row, record, destination, data_root):
    f=row["figure"]
    result=destination/record["output"]
    frozen=frozen_file(row["frozen_rebuild"], data_root)
    direct=frozen_file(row["paper_figure"], data_root)
    same_objects=same_pdf_objects(result,frozen)
    if not same_objects and render_hashes(result)!=render_hashes(frozen):
        raise ValueError(f"{f} differs from the accepted redraw")
    record["previously_validated_output_match"]="PDF page objects and streams" if same_objects else "144 dpi images"
    record["page_count"]=int(row["checked_pages"])
    record["paper_reference"]=row["paper_figure"]
    record["paper_sha256"]=digest(direct)
    record["paper_pdf_byte_identical"]=record["sha256"]==record["paper_sha256"]
    if f=="F3":
        actual=(destination/f/"independent.pdf")
        known=data_root / FROZEN_REDRAWS / "F3/independent.pdf"
        if not same_pdf_objects(actual,known) and render_hashes(actual)!=render_hashes(known):
            raise ValueError("The independent Figure 3b differs from the accepted redraw")
        record["figure_3_independent_version_verified"]=True
    return record

def render_selected(requested, catalog, destination, data_root):
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(draw_one, fig, catalog[fig], destination, data_root) for fig in requested]
        return [task.result() for task in tasks]

def check_locked(targets, catalog, data_root):
    subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=REPO,check=True)
    files={}
    by_figure={key:set() for key in targets}
    lock=rows(MANIFESTS / "frozen_inputs.tsv")
    for row in lock:
        key=row["figure"]
        if key not in by_figure:
            continue
        path=row["path"]
        by_figure[key].add(frozen_file(path, data_root).relative_to(data_root).as_posix())
        if path in files and files[path]!=row["sha256"]:
            raise ValueError(f"Conflicting SHA-256 values for frozen path {path}")
        files[path]=row["sha256"]
    for key in targets:
        if not by_figure[key]:
            raise ValueError(f"No frozen input manifest for {key}")
        for path,checksum in ((catalog[key]["paper_figure"],catalog[key]["paper_figure_sha256"]),
                              (catalog[key]["frozen_rebuild"],catalog[key]["frozen_rebuild_sha256"])):
            if files.get(path)!=checksum:
                raise ValueError(f"Missing accepted figure SHA-256 for {key}: {path}")
    for name,expected in files.items():
        path=frozen_file(name, data_root)
        if digest(path)!=expected:
            raise ValueError(f"Frozen file SHA-256 mismatch: {name}")
    return by_figure,len(files)

def report_run(command, requested, catalog, data_root, output_root):
    if not data_root.is_dir():
        raise ValueError("Set --data-root or CREST_DATA_ROOT to the directory containing the frozen inputs.")
    output_root.mkdir(parents=True, exist_ok=True)
    destination=Path(tempfile.mkdtemp(prefix="crest_run_", dir=output_root))
    print(f"Output directory: {destination}",flush=True)
    receipt={
        "status":"RUNNING","utc":datetime.now(timezone.utc).isoformat(),"command":command,
        "repo_commit":commit_id(),"repo_manifest_sha256":digest(REPO/"SHA256SUMS"),
        "requested_figures":requested,"figures":[],
    }
    try:
        expected=json_file(MANIFESTS / "environment.json")
        measured=environment(destination)
        save_json(destination/"environment.json",measured)
        if measured!=expected:
            differences=[k for k in expected if measured.get(k)!=expected[k]]
            raise ValueError(f"The runtime differs from the verified environment. See {destination/'environment.json'}. Fields: {' '.join(differences)}")
        frozen,n=check_locked(requested, catalog, data_root)
        receipt["unique_frozen_paths_checked"]=n
        if command in ("draw","verify"):
            for record in render_selected(requested, catalog, destination, data_root):
                key=record["figure"]
                unknown=set(record["observed_frozen_reads"])-frozen[key]
                if unknown:
                    raise ValueError(f"{key} read files missing from the manifest: {sorted(unknown)}")
                if not set(record["executables"])<= {sys.executable,"/usr/bin/fc-list"}:
                    raise ValueError(f"{key} invoked an unexpected executable: {record['executables']}")
                record["executables"]=[Path(name).name for name in record["executables"]]
                if command=="verify":
                    record=verify_one(catalog[key], record, destination, data_root)
                receipt["figures"].append(record)
            check_locked(requested, catalog, data_root)
        receipt["status"]="PASS"
    except Exception as exc:
        receipt["status"]="FAIL"
        receipt["error"]=str(exc)
        raise
    finally:
        save_json(destination/"validation.json",receipt)
    print(f"Passed. Report: {destination/'validation.json'}",flush=True)

def main():
    catalog=figure_rows()
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--data-root", default=argparse.SUPPRESS,
                       help="Frozen input directory (overrides CREST_DATA_ROOT)")
    paths.add_argument("--output-root", default=argparse.SUPPRESS,
                       help="Directory for replay runs (overrides CREST_OUTPUT_ROOT)")
    parser = argparse.ArgumentParser(prog="crest", description=__doc__, parents=[paths])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list",help="List the experimental figures")
    show=sub.add_parser("show",help="Show the selected figure's entrypoint and frozen SHA-256 values")
    show.add_argument("figure",choices=catalog)
    sub.add_parser("env",help="Report the Python libraries, fonts and tools in the current runtime")
    for name,help in (("check","Verify the environment and frozen input hashes"),("draw","Redraw from frozen inputs"),
                      ("verify","Redraw from frozen inputs and compare with the accepted figures")):
        new = sub.add_parser(name, help=help, parents=[paths])
        new.add_argument("figures",nargs="*",metavar="FIGURE")
    args=parser.parse_args()
    if args.command=="list":
        for key,row in catalog.items():
            print(f"{key}\t{row['experiment']}\t{row['entry']}")
    elif args.command=="env":
        with tempfile.TemporaryDirectory(prefix="crest_env_") as temp:
            print(json.dumps(environment(Path(temp)),ensure_ascii=False,indent=2))
    elif args.command=="show":
        row=catalog[args.figure]
        print(json.dumps(row,ensure_ascii=False,indent=2))
        for lock in rows(MANIFESTS / "frozen_inputs.tsv"):
            if lock["figure"]==args.figure:
                print(f"{lock['path']}\t{lock['role']}\t{lock['sha256']}")
    else:
        requested=list(dict.fromkeys(args.figures or catalog))
        unknown=set(requested)-catalog.keys()
        if unknown:
            parser.error("Unknown figure identifier(s): "+" ".join(sorted(unknown)))
        data_root = Path(getattr(args, "data_root", os.environ.get("CREST_DATA_ROOT", REPO / "frozen-data")))
        output_root = Path(getattr(args, "output_root", os.environ.get("CREST_OUTPUT_ROOT", REPO / "outputs")))
        report_run(args.command, requested, catalog,
                   data_root.expanduser().resolve(), output_root.expanduser().resolve())

if __name__=="__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Failed: {exc}",file=sys.stderr)
        sys.exit(1)

