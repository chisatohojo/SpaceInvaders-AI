"""Run CPU and CUDA suites serially with a noninteractive progress counter."""
from pathlib import Path
import subprocess
from phase20.common import save,read
from . import WORK,RESULT,RUNS
from .progress import Progress


def main():
    final=(WORK/"started.json").exists()
    original=read(WORK/"progress.json",{})
    p=Progress(final,formal=final)
    if final:
        p.data.update(states=dict.fromkeys(RUNS,"完了"),total=original["total"],
                      cumulative=original["cumulative"],milestone=original.get("milestone"))
    runs=[]
    for i,(venv,target,n) in enumerate([(".venv","discover",119),
                     (".venv-cuda","test_phase20.LearningTests.test_cuda_update_and_checkpoint",1)]):
        p.stage(i+4 if final else i,7 if final else 2,"最終試験" if final else "事前試験","CPU 回帰試験" if not i else "CUDA 回帰試験",n,"audit" if final else None)
        log=WORK/(f"final_tests_{i}.log" if final else f"tests_{i}.log")
        cmd=[str(Path(venv)/"Scripts/python.exe"),"-m","unittest",target,"-v"]
        with log.open("wb") as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                try:
                    proc.wait(2)
                except subprocess.TimeoutExpired:
                    data=log.read_bytes()
                    p.tick(min(n,sum(data.count(k) for k in (b"... ok",b"... skipped"))))
        if proc.returncode:
            p.write(force=True,state="異常終了",task="テスト結果を確認")
            raise RuntimeError(log.read_bytes()[-1500:])
        p.tick(n)
        summary=log.read_bytes().split(b"----------------------------------------------------------------------")[-1].decode(errors="replace").strip()
        print(summary,flush=True)
        runs.append(dict(environment=venv,result=summary))
    save(RESULT/("final_tests.json" if final else "tests.json"),runs)
    if not final:
        p.write(force=True,state="完了",task="CPU・CUDA 回帰試験完了")


if __name__=="__main__":
    from phase20.__main__ import exclusive
    with exclusive(WORK):
        main()
