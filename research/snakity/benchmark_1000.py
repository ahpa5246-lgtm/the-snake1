"""Predeclared, frozen-policy 1,000-game evaluation. No training or promotion."""
import argparse, hashlib, json, math, random, statistics, time
from pathlib import Path
from benchmark import mask, ROOT, RecurrentAgent, _DeployedPolicyAgent, _direction_map

PAIRS = 500
FIRST_SEED = 981000
MIXES = [("tactical","tactical"),("random","random"),("greedy","greedy"),
         ("tactical","greedy"),("hybrid","tactical")]
DIRECTIONS = {"up":(0,1),"down":(0,-1),"left":(-1,0),"right":(1,0)}
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Scripted:
    def __init__(self, kind, seed):
        self.kind, self.rng = kind, random.Random(seed)
    def choose(self, raw):
        board, you = raw["board"], raw["you"]
        x,y = you["head"]["x"],you["head"]["y"]
        bodies = {(p["x"],p["y"]) for s in board["snakes"] for p in s["body"][:-1] if p is not None and p["x"]>=0}
        moves=[d for d,(dx,dy) in DIRECTIONS.items() if 0<=x+dx<15 and 0<=y+dy<15 and (x+dx,y+dy) not in bodies]
        if not moves: return self.rng.choice(list(DIRECTIONS))
        self.rng.shuffle(moves)
        food=board["food"]
        if self.kind=="greedy" and food:
            return min(moves,key=lambda d:min(abs(x+DIRECTIONS[d][0]-p["x"])+abs(y+DIRECTIONS[d][1]-p["y"]) for p in food))
        return moves[0]

def scenario(hisss, index):
    seed=FIRST_SEED+index
    rng=random.Random(seed)
    cfg=hisss.restricted_standard_config()
    cfg.all_actions_legal=True  # submit the real decision, never rescue a bad move
    # Half fixed-food for matched reproducibility; half replenished for endurance.
    replenished=(index//5)%2==1
    cfg.food_spawn_chance=100 if replenished else 0
    cfg.min_food=1 if replenished else 0
    heads=[(7,1),(7,13),(1,7),(13,7)]
    rng.shuffle(heads)
    cfg.init_snake_pos={i:[list(h)]*3 for i,h in enumerate(heads)}
    cells=[[x,y] for x in range(15) for y in range(15) if (x,y) not in heads]
    rng.shuffle(cells)
    cfg.init_food_pos=cells[:(4,12,24)[(index//10)%3]]
    return cfg, replenished

def run_match(path, baseline, meta, index, cs, bs, max_turns):
    import hisss
    from main import _game_memory
    seed=FIRST_SEED+index
    cfg,replenished=scenario(hisss,index)
    env=hisss.BattleSnakeGame(cfg)
    dirs=_direction_map(hisss)
    mix=MIXES[index%len(MIXES)]
    agents=[None]*4
    for i,kind in zip([i for i in range(4) if i not in (cs,bs)],mix):
        agents[i]=(_DeployedPolicyAgent(baseline if kind=="hybrid" else None,meta.board_size,f"eval-{index}-{cs}-{i}")
                   if kind in ("hybrid","tactical") else Scripted(kind,seed*4+i))
    agents[cs]=RecurrentAgent(path)
    agents[bs]=_DeployedPolicyAgent(baseline,meta.board_size,f"eval-{index}-{cs}-baseline")
    alive=set(env.players_alive())
    deaths={}; invalid=[0]*4; times=[[] for _ in range(4)]
    prev_food=None; turn=0
    while alive and not env.is_terminal() and turn<max_turns:
        turn+=1
        order=list(env.players_at_turn())
        raws=[json.loads(hisss.to_battlesnake_json(env,i)) for i in order]
        if not raws: break
        food={(p["x"],p["y"]) for p in raws[0]["board"]["food"]}
        spawned=food-prev_food if prev_food is not None else set()
        prev_food=food
        actions=[]
        for i,raw in zip(order,raws):
            raw=mask(raw)
            # Announce a single newly spawned apple, as Blackout does.
            if len(spawned)==1:
                x,y=next(iter(spawned))
                raw["board"]["food"]=[p for p in raw["board"]["food"] if (p["x"],p["y"])!=(x,y)]
                raw["board"]["food"].append({"x":x,"y":y,"spawn_turn":raw["turn"]})
            start=time.perf_counter()
            direction=agents[i].choose(raw)
            times[i].append((time.perf_counter()-start)*1000)
            if direction not in dirs:
                invalid[i]+=1
                raise RuntimeError(f"Invalid direction {direction!r}; do not conceal policy failure")
            actions.append(dirs[direction])
        env.step(actions=tuple(actions))
        new=set(env.players_alive())
        for i in alive-new: deaths[i]=turn
        alive=new
    for a in agents:
        if hasattr(a,"tag"): _game_memory.pop(a.tag,None)
    winner=next(iter(alive)) if len(alive)==1 else None
    survival=[deaths.get(i,turn+1) for i in range(4)]
    def result(i):
        # Standard contest placement points, split ties including turn-capped survivors.
        better=sum(s>survival[i] for s in survival)
        equal=sum(s==survival[i] for s in survival)
        points=sum([2,1,0,0][j] for j in range(better,better+equal))/equal
        return dict(won=winner==i,survival=min(turn,survival[i]),points=points,
                    invalid=invalid[i],early_death=int(i in deaths and deaths[i]<=10),
                    over_budget=sum(t>200 for t in times[i]),latency_ms=times[i],
                    neural_inferences=getattr(agents[i],"neural_inferences",None))
    return dict(index=index,seed=seed,candidate_slot=cs,baseline_slot=bs,opponents=list(mix),
                replenished=replenished,turns=turn,capped=turn>=max_turns and len(alive)>1,
                candidate=result(cs),baseline=result(bs))

def main():
    import torch
    from neural_policy import load_checkpoint
    import logging
    logging.getLogger().setLevel(logging.WARNING)
    p=argparse.ArgumentParser()
    p.add_argument("--candidate",required=True,type=Path)
    p.add_argument("--baseline",type=Path,default=ROOT/"training/checkpoints/neural/champion.pt")
    p.add_argument("--shard",required=True,type=int,choices=range(10))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--turns",type=int,default=300)
    a=p.parse_args()
    torch.set_num_threads(1)
    baseline,meta,_=load_checkpoint(a.baseline,device="cpu")
    # Excluded warm-up, including Numba compilation.
    run_match(a.candidate,baseline,meta,0,0,1,12)
    report=dict(shard=a.shard,candidate_sha256=sha(a.candidate),baseline_sha256=sha(a.baseline),matches=[])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for i in range(a.shard*50,(a.shard+1)*50):
        cs,bs=i%4,(i+1+(i//4)%3)%4
        for c,b in ((cs,bs),(bs,cs)):
            r=run_match(a.candidate,baseline,meta,i,c,b,a.turns)
            report["matches"].append(r)
        if (i+1)%5==0:
            print(f"Shard {a.shard}: {len(report['matches'])}/100 games",flush=True)
            a.output.write_text(json.dumps(report))
    if report["candidate_sha256"]!=sha(a.candidate) or report["baseline_sha256"]!=sha(a.baseline):
        raise RuntimeError("Frozen checkpoints changed during evaluation")
    print("Completed",len(report["matches"]),"matches")
if __name__=="__main__": main()
