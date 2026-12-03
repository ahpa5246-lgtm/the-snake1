"""Paired partial-observation regression against the existing deployed hybrid.
Fixed initial food and no respawns: not an official Blackout tournament.
"""
import argparse, copy, hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adapter import RecurrentAgent
from training.evaluate_candidate import _fixed_scenario, _DeployedPolicyAgent, select_legal_action
from training.neural_selfplay import _direction_map

def mask(raw):
    d = copy.deepcopy(raw)
    h = d["you"]["head"]
    def visible(p):
        return isinstance(p, dict) and p.get("x",-1)>=0 and p.get("y",-1)>=0 and abs(p["x"]-h["x"])+abs(p["y"]-h["y"])<=5
    d["game"]["ruleset"].setdefault("settings",{})["viewRadius"]=5
    d["board"]["food"]=[p for p in d["board"]["food"] if visible(p)]
    for s in d["board"]["snakes"]:
        if s["id"]==d["you"]["id"]: continue
        s["body"]=[p if visible(p) else {"x":-1,"y":-1} for p in s["body"]]
        s["head"]=s["head"] if visible(s.get("head")) else {"x":-1,"y":-1}
        s["length"]=max(3,sum(visible(p) for p in s["body"]))
        s["health"]=100
        s["body"]=s["body"][:max(3,max((i+1 for i,p in enumerate(s["body"]) if visible(p)),default=0))]
    return d

def match(path, baseline, meta, seed, cs, bs, limit):
    import hisss
    from main import _game_memory
    env=hisss.BattleSnakeGame(_fixed_scenario(hisss,seed))
    dirs=_direction_map(hisss)
    agents=[_DeployedPolicyAgent(None,meta.board_size,f"rec-{seed}-{cs}-{i}") for i in range(4)]
    agents[bs]=_DeployedPolicyAgent(baseline,meta.board_size,f"rec-{seed}-{cs}-baseline")
    agents[cs]=RecurrentAgent(path)
    alive=set(env.players_alive())
    deaths={}
    invalid=[0]*4; late=[0]*4; count=[0]*4; times=[0.]*4
    turn=0
    while turn<limit and not env.is_terminal():
        turn+=1
        actions=[]
        for i in env.players_at_turn():
            raw=mask(json.loads(hisss.to_battlesnake_json(env,i)))
            start=time.monotonic()
            direction=agents[i].choose(raw)
            elapsed=time.monotonic()-start
            count[i]+=1; times[i]+=elapsed; late[i]+=elapsed>.2
            action,bad=select_legal_action(dirs.get(direction),env.available_actions(i),dirs.values())
            invalid[i]+=int(bad)
            actions.append(action)
        env.step(actions=tuple(actions))
        new=set(env.players_alive())
        for i in alive-new: deaths[i]=turn
        alive=new
    for a in agents:
        if hasattr(a,"tag"): _game_memory.pop(a.tag,None)
    winner=next(iter(alive)) if len(alive)==1 else None
    def result(i):
        return dict(won=winner==i,survival=deaths.get(i,turn+1),invalid=invalid[i],over_budget=late[i],moves=count[i],mean_ms=1000*times[i]/max(1,count[i]))
    c,b=result(cs),result(bs)
    outcome="candidate" if c["survival"]>b["survival"] else "baseline" if b["survival"]>c["survival"] else "draw"
    return dict(seed=seed,candidate_slot=cs,baseline_slot=bs,outcome=outcome,candidate=c,baseline=b)

def main():
    import torch
    from neural_policy import load_checkpoint
    p=argparse.ArgumentParser()
    p.add_argument("--candidate",required=True,type=Path)
    p.add_argument("--baseline",type=Path,default=ROOT/"training/checkpoints/neural/champion.pt")
    p.add_argument("--seeds",type=int,default=32)
    p.add_argument("--turns",type=int,default=300)
    p.add_argument("--output",type=Path,default=Path("benchmark-report.json"))
    a=p.parse_args()
    if a.seeds<1: p.error("seeds must be positive")
    torch.set_num_threads(2)
    baseline,meta,_=load_checkpoint(a.baseline,device="cpu")
    results=[]
    for i in range(a.seeds):
        x,y=i%4,(i+1)%4
        for c,b in ((x,y),(y,x)):
            r=match(a.candidate,baseline,meta,920000+i,c,b,a.turns)
            results.append(r); print(json.dumps(r),flush=True)
    n=len(results)
    report=dict(games=n,candidate_win_rate=sum(r["candidate"]["won"] for r in results)/n,baseline_win_rate=sum(r["baseline"]["won"] for r in results)/n,paired_survival_score=sum(1 if r["outcome"]=="candidate" else .5 if r["outcome"]=="draw" else 0 for r in results)/n,candidate_sha256=hashlib.sha256(a.candidate.read_bytes()).hexdigest(),baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),limitations="Fixed initial food, no respawning, approximate visibility",matches=results,promotion_performed=False)
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="matches"},indent=2))

if __name__=="__main__": main()
