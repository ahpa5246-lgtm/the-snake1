"""Conservative offline sequence adaptation from completed real matches.
Off-policy demonstrations are NOT PPO rollouts. Keep original weights frozen.
"""
import argparse, copy, hashlib, json, random
from pathlib import Path
from collections import Counter
import torch
import torch.nn.functional as F
from arena import ArenaAgent, compatible, known_death

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def collect(source, limit):
    games=json.loads(source.read_text()).get("games",[])
    seen=set(); stats=Counter(exported=len(games)); accepted=[]
    for g in games:
        es=g.get("events",[])
        if not es or es[-1].get("type")!="end": stats["incomplete"]+=1;continue
        end=es[-1]; gid=str(end.get("game_id") or g.get("name") or "")
        if not gid or gid in seen: stats["duplicates"]+=1;continue
        seen.add(gid)
        ms=[e for e in es if e.get("type")=="move"]
        if not ms or not compatible(ms[0].get("state",{}),initial=True): stats["incompatible"]+=1;continue
        # Deduplicate retries but reject gaps or contradictory observations.
        byturn={}
        bad=False
        for e in ms:
            n=e.get("turn")
            if n in byturn and (e.get("move")!=byturn[n].get("move") or e.get("state")!=byturn[n].get("state")):bad=True
            byturn[n]=e
        ms=[byturn[i] for i in sorted(byturn)]
        if bad or [e.get("turn") for e in ms]!=list(range(len(ms))) or any(not compatible(e.get("state",{})) or e["state"].get("turn")!=i for i,e in enumerate(ms)):
            stats["gaps_or_incompatible"]+=1;continue
        if not isinstance(end.get("won"),bool):stats["unknown_result"]+=1;continue
        accepted.append((gid,ms,end["won"]))
    random.Random(1729).shuffle(accepted)
    stats["eligible"]=len(accepted)
    return accepted[:limit],dict(stats)

def encode(agent,ms,won):
    agent.reset(); rows=[]
    for e in ms:
        raw=e["state"]; x,s,actions=agent.observe(raw)
        move=e.get("move")
        good=won and move in actions and not known_death(raw,move)
        bad=move in actions and known_death(raw,move)
        rows.append((x,s,actions.index(move) if move in actions else -1,good,bad))
    return rows

def loss_on_chunk(net,ref,chunk,hc,rhc):
    x=torch.cat([v[0] for v in chunk]);s=torch.cat([v[1] for v in chunk])
    logits,_,hc=net.forward_seq(x,s,hc,None,len(chunk),1) if net.priv_enc is None else actor_seq(net,x,s,hc)
    with torch.no_grad(): rlog,_,rhc=actor_seq(ref,x,s,rhc)
    logits=logits.reshape(-1,3);rlog=rlog.reshape(-1,3)
    kl=F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(rlog,dim=-1),reduction="batchmean")
    good=[i for i,v in enumerate(chunk) if v[3]]; bad=[i for i,v in enumerate(chunk) if v[4]]
    loss=0.5*kl
    if good:loss=loss+0.15*F.cross_entropy(logits[good],torch.tensor([chunk[i][2] for i in good]))
    if bad:
        prob=F.softmax(logits[bad],dim=-1)[range(len(bad)),[chunk[i][2] for i in bad]]
        loss=loss-0.3*torch.log((1-prob).clamp_min(1e-6)).mean()
    return loss,tuple(v.detach() for v in hc),tuple(v.detach() for v in rhc)

def actor_seq(net,x,s,hc):
    feats=net.fc(torch.cat((net.conv(x),s),dim=1)); h,c=hc; out=[]
    for feat in feats:
        h,c=net.mem_cell(feat.unsqueeze(0),(h,c));out.append(net.pi(h))
    return torch.stack(out),None,(h,c)

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--base",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--report",type=Path,required=True);p.add_argument("--max-games",type=int,default=96);a=p.parse_args()
    torch.manual_seed(1741);torch.set_num_threads(1)
    games,stats=collect(a.source,a.max_games); agent=ArenaAgent(a.base); net=agent.rt.net; ref=copy.deepcopy(net).eval()
    for param in ref.parameters():param.requires_grad_(False)
    opt=torch.optim.Adam(net.parameters(),lr=1e-5)
    original=digest(a.base); report=dict(stats,base_sha256=original,trained_games=0,training_moves=0,winning_demonstrations=0,known_death_moves=0,holdout_games=0,optimizer_steps=0,promoted=False)
    # Game-level split, never randomize turns. Ref KL anchors the pretrained actor.
    if len(games)>=5:
        test=games[::5]; train=[g for i,g in enumerate(games) if i%5]
        report["holdout_games"]=len(test)
        for gid,ms,won in train:
            try: rows=encode(agent,ms,won)
            except (ValueError,KeyError,TypeError,IndexError):continue
            hc=tuple(torch.zeros(1,net.mem) for _ in range(2));rhc=tuple(v.clone() for v in hc)
            for i in range(0,len(rows),16):
                chunk=rows[i:i+16];loss,hc,rhc=loss_on_chunk(net,ref,chunk,hc,rhc)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),0.5);opt.step()
                report["optimizer_steps"]+=1
            report["trained_games"]+=1;report["training_moves"]+=len(rows)
            report["winning_demonstrations"]+=sum(v[3] for v in rows);report["known_death_moves"]+=sum(v[4] for v in rows)
        # Held-out labels only diagnose imitation, not competitive strength.
        for label,model in (("base",ref),("candidate",net)):
            total=correct=0
            with torch.no_grad():
                for gid,ms,won in test:
                    try:rows=encode(agent,ms,won)
                    except (ValueError,KeyError,TypeError,IndexError):continue
                    if not rows:continue
                    logits,_,_=actor_seq(model,torch.cat([v[0] for v in rows]),torch.cat([v[1] for v in rows]),tuple(torch.zeros(1,model.mem) for _ in range(2)))
                    for v,pred in zip(rows,logits.reshape(-1,3).argmax(1).tolist()):
                        if v[3]:total+=1;correct+=int(pred==v[2])
            report[label+"_heldout_win_move_accuracy"]=correct/total if total else None
        if report["winning_demonstrations"]+report["known_death_moves"]>0:
            a.output.parent.mkdir(parents=True,exist_ok=True)
            torch.save({"model":net.state_dict(),"mode":"standard11","base_sha256":original,"optimizer_steps":report["optimizer_steps"]},a.output)
            report["candidate_sha256"]=digest(a.output)
    assert digest(a.base)==original
    a.report.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
