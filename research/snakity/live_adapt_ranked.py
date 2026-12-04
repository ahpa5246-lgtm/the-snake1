"""Offline real-game auxiliary learning. Never PPO on archived trajectories.
Only train split; an immutable candidate and consumed-ID manifest are produced.
"""
import argparse,copy,hashlib,json,sqlite3,random
from pathlib import Path
import torch
from standard11 import StandardAgent,allowed_actions
from train_standard_gpu import load_net,save_snapshot,digest
from live_sequence import actor_seq
import torch.nn.functional as F
from arena import compatible,known_death

def main():
    p=argparse.ArgumentParser();p.add_argument("--db",type=Path,default=Path("league/live.sqlite"));p.add_argument("--base",type=Path,required=True);p.add_argument("--archive",type=Path,default=Path("league/models"));p.add_argument("--max-games",type=int,default=64);a=p.parse_args()
    if not a.db.exists():print("No ranked archive; skip");return
    torch.set_num_threads(1);torch.manual_seed(771)
    db=sqlite3.connect(a.db);db.execute("CREATE TABLE IF NOT EXISTS adapted(id TEXT PRIMARY KEY, checkpoint TEXT NOT NULL)")
    rows=db.execute("SELECT id,payload FROM games WHERE split='train' AND id NOT IN (SELECT id FROM adapted) ORDER BY id LIMIT ?",(a.max_games,)).fetchall()
    if len(rows)<5:print("Need at least five unused ranked train games; skip");return
    net=load_net(a.base);ref=copy.deepcopy(net).eval();agent=StandardAgent(a.base,net);opt=torch.optim.Adam(net.parameters(),lr=5e-6)
    trained=[];steps=labels=0
    for gid,payload in rows:
        events=json.loads(payload)["events"];end=events[-1];moves={}
        for e in events:
            if e.get("type")=="move":moves.setdefault(e["turn"],e)
        if sorted(moves)!=list(range(len(moves))):continue
        agent.reset();seq=[]
        try:
            for i,e in sorted(moves.items()):
                raw=e["state"];x,s,acts=agent.observe(raw);m=e["move"]
                if m not in acts:seq.append((x,s,-1,0));continue
                # Actual terminal loss + geometrically known collision; never punish all losing moves.
                bad=not end["won"] and i==max(moves) and known_death(raw,m)
                good=end["won"] and acts.index(m) in allowed_actions(raw,acts)
                seq.append((x,s,acts.index(m),-1 if bad else 1 if good else 0))
        except (ValueError,KeyError,TypeError,IndexError):continue
        if not any(v[3] for v in seq):continue
        h=tuple(torch.zeros(1,net.mem) for _ in range(2));rh=tuple(v.clone() for v in h)
        for i in range(0,len(seq),16):
            block=seq[i:i+16];x=torch.cat([v[0] for v in block]);s=torch.cat([v[1] for v in block])
            logits,_,h=actor_seq(net,x,s,h);logits=logits.reshape(-1,3)
            with torch.no_grad():target,_,rh=actor_seq(ref,x,s,rh);target=target.reshape(-1,3)
            h=tuple(v.detach() for v in h);rh=tuple(v.detach() for v in rh)
            good=[j for j,v in enumerate(block) if v[3]==1];bad=[j for j,v in enumerate(block) if v[3]==-1]
            loss=F.kl_div(F.log_softmax(logits,dim=1),F.softmax(target,dim=1),reduction="batchmean")
            if good:loss=loss+.05*F.cross_entropy(logits[good],torch.tensor([block[j][2] for j in good]))
            if bad:
                probs=logits.softmax(1)[bad,[block[j][2] for j in bad]]
                loss=loss-.1*torch.log((1-probs).clamp_min(1e-6)).mean()
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite replay loss")
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True);opt.step()
            labels+=len(good)+len(bad);steps+=1
        trained.append(gid)
    if not labels:print("No reliable labels, no candidate");return
    path=save_snapshot(net,a.archive,a.base,dict(kind="ranked_offline_auxiliary",games=len(trained),labels=labels,optimizer_steps=steps,game_ids=trained,device="cpu"))
    db.executemany("INSERT OR IGNORE INTO adapted VALUES(?,?)",[(gid,digest(path)) for gid in trained]);db.commit()
    print(json.dumps(dict(candidate=str(path),trained_games=len(trained),labels=labels,steps=steps,promoted=False)))
if __name__=="__main__":main()
