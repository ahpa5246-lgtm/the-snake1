"""Held-out 11x11 Standard comparison: adapted vs frozen transfer vs existing hybrid."""
import argparse,json,random,statistics
from pathlib import Path
import torch
import hisss
from arena import ArenaAgent
from benchmark import ROOT,_DeployedPolicyAgent,_direction_map
from neural_policy import load_checkpoint
from main import _game_memory

def match(candidate,base,hybrid,meta,seed,cs,bs):
    rng=random.Random(seed)
    starts=[(1,1),(9,9),(1,9),(9,1)];rng.shuffle(starts)
    cells=[[x,y] for x in range(11) for y in range(11) if (x,y) not in starts];rng.shuffle(cells)
    cfg=hisss.BattleSnakeConfig(num_players=4,w=11,h=11,all_actions_legal=True,min_food=1,food_spawn_chance=15,init_snake_pos={i:[list(v)]*3 for i,v in enumerate(starts)},init_food_pos=cells[:5])
    env=hisss.BattleSnakeGame(cfg); dirs=_direction_map(hisss)
    agents=[_DeployedPolicyAgent(hybrid,meta.board_size,f"std-{seed}-{cs}-{i}") for i in range(4)]
    agents[cs]=ArenaAgent(candidate);agents[bs]=ArenaAgent(base)
    alive=set(env.players_alive());deaths={};turn=0
    while not env.is_terminal() and turn<300:
        turn+=1; actions=[]
        for i in env.players_at_turn():
            raw=json.loads(hisss.to_battlesnake_json(env,i))
            # Full information is deliberately restricted by ArenaAgent's encoder.
            raw["game"]["ruleset"]["name"]="standard";raw["game"]["ruleset"].setdefault("settings",{}).pop("viewRadius",None);raw["game"]["map"]="standard"
            move=agents[i].choose(raw);actions.append(dirs[move])
        env.step(actions=tuple(actions));new=set(env.players_alive())
        for i in alive-new:deaths[i]=turn
        alive=new
    for a in agents:
        if hasattr(a,"tag"):_game_memory.pop(a.tag,None)
    return {"candidate_win":alive=={cs},"base_win":alive=={bs},"hybrid_wins":int(len(alive)==1 and not alive.intersection({cs,bs})),
            "candidate_survival":deaths.get(cs,turn+1),"base_survival":deaths.get(bs,turn+1)}
def main():
    p=argparse.ArgumentParser();p.add_argument("--candidate",type=Path,required=True);p.add_argument("--base",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--pairs",type=int,default=50);a=p.parse_args()
    torch.set_num_threads(1);hybrid,meta,_=load_checkpoint(ROOT/"training/checkpoints/neural/champion.pt",device="cpu")
    rows=[]
    for i in range(a.pairs):
        c,b=i%4,(i+1)%4
        for cs,bs in ((c,b),(b,c)):rows.append(match(a.candidate,a.base,hybrid,meta,733000+i,cs,bs))
    diffs=[sum(int(r["candidate_win"])-int(r["base_win"]) for r in rows[i:i+2])/2 for i in range(0,len(rows),2)]
    rng=random.Random(14);boot=sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(3000))
    report={"games":len(rows),"candidate_win_rate":statistics.mean(r["candidate_win"] for r in rows),"base_win_rate":statistics.mean(r["base_win"] for r in rows),"hybrid_combined_win_rate":statistics.mean(r["hybrid_wins"] for r in rows),"paired_delta_ci95":[boot[75],boot[2924]],"review_eligible":boot[75]>0,"promoted":False,"matches":rows}
    a.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!="matches"},indent=2))
if __name__=="__main__":main()
