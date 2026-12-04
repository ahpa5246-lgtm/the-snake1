"""Frozen 11x11 evaluation against the current production hybrid, no promotion."""
import argparse,json,random,statistics,time,hashlib
from pathlib import Path
import torch,hisss
from benchmark import ROOT,_DeployedPolicyAgent,_direction_map
from neural_policy import load_checkpoint
from main import _game_memory
from standard11 import StandardAgent
from arena import ArenaAgent
from adapter import rt

def match(path,net,hybrid,meta,i,cs,bs,players,kind):
    seed=271000+i;rng=random.Random(seed)
    starts=[(1,1),(9,9),(1,9),(9,1)][:players];rng.shuffle(starts)
    cells=[[x,y] for x in range(11) for y in range(11) if (x,y) not in starts];rng.shuffle(cells)
    cfg=hisss.BattleSnakeConfig(num_players=players,w=11,h=11,all_actions_legal=True,min_food=1,food_spawn_chance=15,init_snake_pos={k:[list(v)]*3 for k,v in enumerate(starts)},init_food_pos=cells[:5])
    env=hisss.BattleSnakeGame(cfg);dirs=_direction_map(hisss)
    agents=[_DeployedPolicyAgent(hybrid if i%2 else None,meta.board_size,f"std-{seed}-{cs}-{k}") for k in range(players)]
    agents[cs]=StandardAgent(path,net) if kind=="full" else ArenaAgent(path,net)
    agents[bs]=_DeployedPolicyAgent(hybrid,meta.board_size,f"std-{seed}-{cs}-baseline")
    alive=set(env.players_alive());deaths={};times=[[],[]];turn=0
    while not env.is_terminal() and turn<350:
        turn+=1;actions=[]
        for k in env.players_at_turn():
            raw=json.loads(hisss.to_battlesnake_json(env,k))
            raw["game"]["ruleset"]["name"]="standard";raw["game"]["ruleset"].setdefault("settings",{}).pop("viewRadius",None);raw["game"]["map"]="standard"
            start=time.perf_counter();m=agents[k].choose(raw);elapsed=(time.perf_counter()-start)*1000
            if k==cs:times[0].append(elapsed)
            if k==bs:times[1].append(elapsed)
            actions.append(dirs[m])
        env.step(actions=tuple(actions));new=set(env.players_alive())
        for k in alive-new:deaths[k]=turn
        alive=new
    for a in agents:
        if hasattr(a,"tag"):_game_memory.pop(a.tag,None)
    return dict(index=i,players=players,kind=kind,candidate_win=alive=={cs},baseline_win=alive=={bs},candidate_survival=deaths.get(cs,turn+1),baseline_survival=deaths.get(bs,turn+1),candidate_ms=times[0],baseline_ms=times[1],capped=turn==350 and len(alive)>1,baseline_inferences=agents[bs].neural_inferences)
def summarize(rows):
    def p95(key):
        v=sorted(t for r in rows for t in r[key]);return v[int(.95*(len(v)-1))]
    return dict(games=len(rows),candidate_win_rate=statistics.mean(r["candidate_win"] for r in rows),baseline_win_rate=statistics.mean(r["baseline_win"] for r in rows),candidate_survival=statistics.mean(r["candidate_survival"] for r in rows),baseline_survival=statistics.mean(r["baseline_survival"] for r in rows),candidate_p95_ms=p95("candidate_ms"),baseline_p95_ms=p95("baseline_ms"),candidate_over_budget=sum(t>200 for r in rows for t in r["candidate_ms"]),baseline_inferences=sum(r["baseline_inferences"] for r in rows),capped=sum(r["capped"] for r in rows))
def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--pairs",type=int,default=50);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);hybrid,meta,_=load_checkpoint(ROOT/"training/checkpoints/neural/champion.pt",device="cpu");net=rt.model(str(a.checkpoint),str(Path(__file__).with_name("model_config.json")),device="cpu").net
    before=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest();rows=[]
    match(a.checkpoint,net,hybrid,meta,9999,0,1,2,"full")
    for i in range(a.pairs):
        players=2 if i%2==0 else 4;c,b=i%players,(i+1)%players
        for cs,bs in ((c,b),(b,c)):rows.append(match(a.checkpoint,net,hybrid,meta,i,cs,bs,players,"full"))
        if (i+1)%10==0:print("Completed",len(rows),"games",flush=True)
    diffs=[sum(int(r["candidate_win"])-int(r["baseline_win"]) for r in rows[i:i+2])/2 for i in range(0,len(rows),2)]
    rng=random.Random(118);boot=sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(3000))
    report=summarize(rows);report.update(duels=summarize([r for r in rows if r["players"]==2]),ffa=summarize([r for r in rows if r["players"]==4]),ci95=[boot[75],boot[2924]],checkpoint_sha256=before,promoted=False)
    assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==before
    a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
