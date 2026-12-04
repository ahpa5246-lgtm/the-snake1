"""Weekly frozen model selection: 8,000 round-robin games + 2,000 fresh gate.
No deployment; checkpoint hashes are checked before and after every tournament.
"""
import argparse,hashlib,itertools,json,random,statistics,time
from pathlib import Path
import torch,hisss
from train_standard_gpu import load_net,create_env,raw_state,digest
from standard11 import StandardAgent
from benchmark import ROOT,_DeployedPolicyAgent,_direction_map
from neural_policy import load_checkpoint
from main import _game_memory

def match(models,ids,paths,hybrid,meta,seed,seat_order):
    n=len(seat_order);env=create_env(hisss,seed,n);dirs=_direction_map(hisss)
    agents=[StandardAgent(paths[k],models[k]) if k in models else _DeployedPolicyAgent(hybrid,meta.board_size,f"league-{seed}-{i}") for i,k in enumerate(seat_order)]
    turns=0;latency=[0]*n;counts=[0]*n;death={}
    alive=set(env.players_alive())
    while not env.is_terminal() and turns<500:
        turns+=1;actions=[]
        for i in env.players_at_turn():
            raw=raw_state(hisss,env,i);start=time.perf_counter();m=agents[i].choose(raw);elapsed=(time.perf_counter()-start)*1000
            latency[i]+=int(elapsed>200);counts[i]+=1;actions.append(dirs[m])
        env.step(actions=tuple(actions));new=set(env.players_alive())
        for i in alive-new:death[i]=turns
        alive=new
    for a in agents:
        if hasattr(a,"tag"):_game_memory.pop(a.tag,None)
    # Sole winner or draw; no artificial winner on turn-cap.
    winner=seat_order[next(iter(alive))] if len(alive)==1 else None
    return dict(seed=seed,players=seat_order,winner=winner,turns=turns,capped=turns==500 and len(alive)>1,over_budget=dict(zip(seat_order,latency)),moves=dict(zip(seat_order,counts)))

def schedule(ids,games,seed):
    """Mirrored duel schedule and rotating 4-player schedule, all ids included."""
    if games%4:raise ValueError("Game count must be divisible by 4")
    rng=random.Random(seed);rotation=list(ids);rng.shuffle(rotation)
    if len(rotation)%2:rotation.append(None)
    pairs=[]
    for _ in range(len(rotation)-1):
        pairs.extend((a,b) for a,b in zip(rotation[:len(rotation)//2],reversed(rotation[len(rotation)//2:])) if a is not None and b is not None)
        rotation=[rotation[0],rotation[-1],*rotation[1:-1]]
    # Balanced prefix of round-robin rounds when a complete all-pairs grid exceeds budget.
    if len(ids)>max(3,games//20):raise ValueError("Too many checkpoints for meaningful weekly coverage; increase budget or predeclare a cohort")
    for i in range(games//4):
        a,b=pairs[i%len(pairs)];s=seed+2*i
        yield s,[a,b];yield s,[b,a]
        # two other distinct entrants where available; hybrid can fill one slot.
        rest=[k for k in ids if k not in (a,b)];rng.shuffle(rest)
        if len(rest)>=2:
            c,d=rest[:2];yield s+1,[a,b,c,d];yield s+1,[b,a,d,c]
        else:
            yield s+1,[a,b];yield s+1,[b,a]

def evaluate(paths,champ,games,seed,out,gate_games=None):
    ids=list(paths)+["incumbent-hybrid"];models={k:load_net(v) for k,v in paths.items()};hybrid,meta,_=load_checkpoint(ROOT/"training/checkpoints/neural/champion.pt",device="cpu")
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=True)
    hashes={k:digest(v) for k,v in paths.items()}
    totals={k:{"games":0,"wins":0,"draws":0,"late":0,"moves":0,"duel_games":0,"duel_wins":0,"ffa_games":0,"ffa_wins":0} for k in ids}
    with (out/"selection.jsonl").open("x") as log:
        for i,(s,seats) in enumerate(schedule(ids,games,seed)):
            row=match(models,ids,paths,hybrid,meta,s,seats);log.write(json.dumps(row)+"\n")
            for k in seats:
                t=totals[k];t["games"]+=1;t["wins"]+=int(row["winner"]==k);t["draws"]+=int(row["winner"] is None);t["late"]+=row["over_budget"][k];t["moves"]+=row["moves"][k]
                mode="duel" if len(seats)==2 else "ffa";t[mode+"_games"]+=1;t[mode+"_wins"]+=int(row["winner"]==k)
            if (i+1)%100==0:log.flush();print("selection",i+1,"/",games,flush=True)
    def score(k):
        t=totals[k];return .5*(t["duel_wins"]/t["duel_games"] if t["duel_games"] else 0)+.5*(t["ffa_wins"]/t["ffa_games"] if t["ffa_games"] else 0)
    ranked=sorted(ids,key=score,reverse=True);candidate=max(paths,key=score)
    report=dict(selection_games=games,all_pairs_covered=(len(ids)*(len(ids)-1)//2<=games//4),ranking=[dict(id=k,score=score(k),**totals[k]) for k in ranked],selected=candidate,champion=champ,hashes=hashes,production_promoted=False,external_gate_required=True)
    selected=candidate
    if candidate==champ and len(paths)>1:
        candidate=max((k for k in paths if k!=champ),key=score)
    if candidate!=champ:
        # Exactly 2,000 fresh games in full run: half duels, half FFA with fixed hybrid and another frozen model where available.
        g=gate_games if gate_games is not None else games//4;g-=g%4
        if g>=4:
            rng=random.Random(seed+9_000_000);strata={"duel":[],"ffa":[]}
            with (out/"gate.jsonl").open("x") as log:
                for j in range(g//4):
                    s=seed+9_000_000+j*2;others=[k for k in paths if k not in (candidate,champ)]
                    other=rng.choice(others) if others else None
                    for mode,seats in [("duel",[candidate,champ]),("ffa",[candidate,champ,"incumbent-hybrid",other] if other else [candidate,champ])]:
                        block=[]
                        for order in [seats,[seats[1],seats[0],*seats[2:]]]:
                            row=match(models,ids,paths,hybrid,meta,s+(mode=="ffa"),order);log.write(json.dumps(row)+"\n")
                            block.append(int(row["winner"]==candidate)-int(row["winner"]==champ))
                        strata[mode].append(statistics.mean(block))
                    if (j+1)%50==0:log.flush();print("gate",(j+1)*4,"/",g,flush=True)
            bootstrap={}
            for k,v in strata.items():
                samples=sorted(statistics.mean(rng.choices(v,k=len(v))) for _ in range(2000));bootstrap[k]={"difference":statistics.mean(v),"ci95":[samples[50],samples[1949]]}
            report.update(gate_games=g,gate=bootstrap,challenger=candidate,internal_pass=selected!=champ and all(v["ci95"][0]>0 for v in bootstrap.values()) and len(paths)>=3)
    else:
        report.update(gate_games=0,internal_pass=False,reason="Current champion won selection; retain it.")
    assert hashes=={k:digest(v) for k,v in paths.items()}
    (out/"report.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument("--base",type=Path,required=True);p.add_argument("--champion",type=Path);p.add_argument("--archive",type=Path,default=Path("league/models"));p.add_argument("--games",type=int,default=8000);p.add_argument("--gate-games",type=int,default=2000);p.add_argument("--seed",type=int,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    allpaths=[a.base,*(sorted(a.archive.glob("*.pt"))),*([a.champion] if a.champion else [])]
    paths={digest(v):v for v in allpaths}
    if len(paths)<2:raise RuntimeError("Need at least two distinct checkpoints; do not fabricate a league")
    evaluate(paths,digest(a.champion or a.base),a.games,a.seed,a.output,a.gate_games)
if __name__=="__main__":main()
