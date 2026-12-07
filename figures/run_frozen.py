"""Execute a figure script with writes confined to its new run directory."""
import os
from pathlib import Path
import runpy
import sys

run_root=Path(os.environ["CREST_DRAW_RUN"]).resolve()
data_root = Path(os.environ["CREST_DATA_ROOT"]).resolve()
legacy_setting = os.environ.get("CREST_LEGACY_DATA_ROOT")
legacy_root = Path(legacy_setting).expanduser() if legacy_setting else None
if legacy_root is not None and not legacy_root.is_absolute():
    raise ValueError("CREST_LEGACY_DATA_ROOT must be an absolute path")
historical_data_root = data_root
if legacy_root is not None and os.environ.get("CREST_RELOCATION_LIBRARY"):
    # The relocation adapter preserves logical identities used by archived renderers.
    # Physical read evidence is still recorded under the configured frozen data root.
    historical_data_root = legacy_root
mutations={
    "os.chmod":(0,), "os.chown":(0,), "os.link":(0,1), "os.mkdir":(0,),
    "os.remove":(0,), "os.rename":(0,1), "os.rmdir":(0,), "os.symlink":(1,),
    "os.truncate":(0,), "os.utime":(0,),
}
write_flags=os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND
font_command=Path("/usr/bin/fc-list")

def frozen_input_path(value):
    """Resolve historical manifest paths within the selected frozen input tree."""
    path = Path(value)
    if legacy_root is not None and legacy_root in path.parents:
        return data_root / path.relative_to(legacy_root)
    return path

def restrict_write(value):
    if value is None or isinstance(value,int):
        return
    path=Path(os.fsdecode(value)).resolve()
    if path!=run_root and run_root not in path.parents:
        raise PermissionError(f"Figure replay may write only inside the current run directory: {path}")

def audit(event,args):
    if event=="open":
        if args[2] is not None and args[2]&write_flags:
            restrict_write(args[0])
    elif event in mutations:
        for index in mutations[event]:
            restrict_write(args[index])
    elif event=="subprocess.Popen":
        path=Path(os.fsdecode(args[0]))
        if path.name!=font_command.name:
            raise PermissionError(f"Figure replay may run only the font discovery command: {path}")
    elif event in {"os.system","os.exec","os.posix_spawn"}:
        raise PermissionError(f"Figure replay may not launch other processes: {event}")

sys.addaudithook(audit)
script=Path(sys.argv[1]).resolve()
sys.argv=sys.argv[1:]
runpy.run_path(
    str(script),
    init_globals={
        "frozen_input_path": frozen_input_path,
        "historical_data_root": historical_data_root,
    },
    run_name="__main__",
)

