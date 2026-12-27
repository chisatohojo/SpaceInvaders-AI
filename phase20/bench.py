from .common import RESULT, Progress, usage, save


def main():
    p = Progress()
    from .train import train
    rows = []
    for n in (4,16):
        p.write(force=True,task=f"事前測定  {n} 並列",seed=19000000,run="D0",unit_done=0,unit_total=60)
        result = train("D0-test",19000000,n,p,benchmark_s=60)
        result.update(usage(p.samples))
        rows.append(result)
        print(result, flush=True)
        save(RESULT/"benchmark.json",rows)
    p.write(force=True,state="完了",task="事前測定完了",unit_done=60)


if __name__ == "__main__":
    main()
