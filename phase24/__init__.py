from pathlib import Path
from phase20.common import GAMMA_RUNS as RUNS, GAMMA_SEEDS as INDEPENDENT, GAMMAS, locations

WORK,RESULT,STATUS=locations("O1",phase24=True)
ALL={**{r.replace("G1","G0"):s for r,s in RUNS.items() if "G1" in r},**RUNS}


def folder(run,local=False):
    if "G0" in run:
        return Path("outputs" if local else "research")/"phase23"/run.replace("G0","L0")
    return (WORK if local else RESULT)/run


def discount(run):
    return GAMMAS[run.split("-")[1]]
