"""Execute a vetted figure script with writes confined to its new HPC run directory."""
import os
from pathlib import Path
import runpy
import sys

run_root=Path(os.environ["CREST_DRAW_RUN"]).resolve()
mutations={
    "os.chmod":(0,), "os.chown":(0,), "os.link":(0,1), "os.mkdir":(0,),
    "os.remove":(0,), "os.rename":(0,1), "os.rmdir":(0,), "os.symlink":(1,),
    "os.truncate":(0,), "os.utime":(0,),
}
write_flags=os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND
font_command=Path("/usr/bin/fc-list")

def restrict_write(value):
    if value is None or isinstance(value,int):
        return
    path=Path(os.fsdecode(value)).resolve()
    if path!=run_root and run_root not in path.parents:
        raise PermissionError(f"重绘只能写入本次超算输出目录 {path}")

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
            raise PermissionError(f"绘图程序只能调用字体查询 {path}")
    elif event in {"os.system","os.exec","os.posix_spawn"}:
        raise PermissionError(f"绘图程序不能启动其他执行流程 {event}")

sys.addaudithook(audit)
script=Path(sys.argv[1]).resolve()
sys.argv=sys.argv[1:]
runpy.run_path(str(script),run_name="__main__")

