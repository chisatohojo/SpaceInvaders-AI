"""Keep a matched game example at each exponent, plus examples from the old holdout."""
from hashlib import sha256
from phase20.evaluate import episode,save_trace
from phase20.common import read,save
from . import RESULT,ALPHA,model,LIMIT,folder


def main():
    cases=[g for g in read(RESULT/"endgame.json") if g["source"]=="phase29"]
    picks={f"matched_{k}":(f"M1-{k}-S2",50200007) for k in ALPHA}
    for name,condition in [("clear",lambda g:g["clear"]),("ground",lambda g:g["ground"]),
           ("hit",lambda g:g["terminal_hit"]),("last",lambda g:not g["clear"] and g["frames1"])]:
        r=next(g for g in cases if condition(g))
        picks["prior_"+name]=(r["run"],r["seed"])
    data={}
    for key,(run,seed) in picks.items():
        d=folder(run) if key.startswith("prior") else RESULT/run
        row=next(g for g in read(d/"games.json") if g["step"]==LIMIT and g["seed"]==seed)
        path=model(run,LIMIT)
        g=episode((path,LIMIT,"L",seed,"R0"))
        assert sha256(g["moves"].encode()).hexdigest()==row["actions_sha256"]
        save_trace(RESULT/"replays"/(key+".json"),g,run,path)
        data[key]=dict(run=run,seed=seed,score=g["score"],kills=g["kills"],clears=g["clears"])
    save(RESULT/"focus.json",data)


if __name__=="__main__":
    main()
