"""An independent viewer. One process per monitored workspace or test status file."""
from pathlib import Path
import os
import subprocess
import sys


def launch(*args):
    exe=Path(sys.executable)
    if os.name=="nt":
        exe=exe.with_name("pythonw.exe")
    return subprocess.Popen([str(exe),"-m","phase20.monitor",*map(str,args)],
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=="nt" else 0,
                            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def viewer_lock(path):
    path.parent.mkdir(exist_ok=True,parents=True)
    f=path.open("a+b")
    f.seek(0)
    try:
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None
