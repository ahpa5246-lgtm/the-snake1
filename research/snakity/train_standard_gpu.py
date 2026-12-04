"""11x11 recurrent actor-only clipped policy-gradient, on-policy Hisss rollouts.
Uses the exact production encoder and action constraints. No privileged critic
or stale behavior logs in PPO. Frozen reference and immutable checkpoints.
"""
import argparse,copy,hashlib,json,random,time,os,subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from standard11 import StandardAgent,allowed_actions
from adapter import rt
from benchmark import ROOT,_DeployedPolicyAgent,_direction_map
from neural_policy import load_checkpoint
from main import _game_memory

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_snapshot(net,folder,base,meta):
    folder.mkdir(parents=True,exist_ok=True)
    tmp=folder/(".candidate-"+str(os.getpid())+".tmp")
    torch.save({"model":{k:v.detach().cpu() for k,v in net.state_dict().items()},"mode":"standard11","parent":digest(base),"training":meta},tmp)
    sha=digest(tmp);dest=folder/(sha+".pt")
    if dest.exists():tmp.unlink()
    else:os.replace(tmp,dest)
    (folder/(sha+".json")).write_text(json.dumps(dict(meta,sha256=sha,parent=digest(base)),indent=2))
    return dest

def raw_state(hisss,env,i):
    raw=json.loads(hisss.to_battlesnake_json(env,i));raw["game"]["ruleset"]["name"]="standard";raw["game"]["ruleset"].setdefault("settings",{}).pop("viewRadius",None);raw["game"]["map"]="standard";return raw

def create_env(hisss,seed,players):
    rng=random.Random(seed)
    starts=[(1,1),(9,9),(1,9),(9,1)][:players];rng.shuffle(starts)
    cells=[[x,y] for x in range(11) for y in range(11) if (x,y) not in starts];rng.shuffle(cells)
    cfg=hisss.BattleSnakeConfig(num_players=players,w=11,h=11,all_actions_legal=True,min_food=1,food_spawn_chance=15,init_snake_pos={i:[list(h)]*3 for i,h in enumerate(starts)},init_food_pos=cells[:5])
    return hisss.BattleSnakeGame(cfg)

def load_net(path,device="cpu"):
    return rt.model(str(path),str(Path(__file__).with_name("model_config.json")),device=device).net

def rollout(net,base,opponents,hybrid,meta,batch,seed,max_turns,device):
    import hisss
    dirs=_direction_map(hisss);rng=random.Random(seed)
    games=[]
    # CPU encoder instances never execute their shared network; batched GPU actor below.
    for i in range(batch):
        n=2 if i%2==0 else 4;seat=rng.randrange(n)
        agents=[_DeployedPolicyAgent(hybrid if rng.random()<.5 else None,meta.board_size,f"gpu-{seed}-{i}-{k}") if not opponents or rng.random()<.35 else StandardAgent(base,rng.choice(opponents)) for k in range(n)]
        agents[seat]=StandardAgent(base,net)
        games.append(dict(env=create_env(hisss,seed+i,n),agents=agents,seat=seat,rows=[],hc=tuple(torch.zeros(1,net.mem,device=device) for _ in range(2)),done=False))
    for turn in range(max_turns):
        active=[];obs=[];scal=[];masks=[];names=[]
        for j,g in enumerate(games):
            if g["done"]:continue
            env=g["env"];seat=g["seat"]
            if env.is_terminal() or seat not in env.players_alive():g["done"]=True;continue
            raw=raw_state(hisss,env,seat);x,s,actions=g["agents"][seat].observe(raw)
            mask=torch.tensor([i in allowed_actions(raw,actions) for i in range(3)],dtype=torch.bool)
            active.append(j);obs.append(x);scal.append(s);masks.append(mask);names.append(actions)
        if not active:break
        x=torch.cat(obs).to(device);s=torch.cat(scal).to(device);mask=torch.stack(masks).to(device)
        hc=tuple(torch.cat([games[j]["hc"][k] for j in active]) for k in range(2))
        with torch.no_grad():
            logits,_,new=net(x,s,hc,priv=None);dist=torch.distributions.Categorical(logits=logits.masked_fill(~mask,-1e9));a=dist.sample();lp=dist.log_prob(a)
        for k,j in enumerate(active):
            g=games[j];env=g["env"];seat=g["seat"];action=int(a[k])
            g["rows"].append((obs[k],scal[k],masks[k],action,float(lp[k]),tuple(v[k:k+1].cpu() for v in hc)))
            g["hc"]=tuple(v[k:k+1].detach() for v in new)
            moves=[]
            for i in env.players_at_turn():
                move=names[k][action] if i==seat else g["agents"][i].choose(raw_state(hisss,env,i))
                moves.append(dirs[move])
            env.step(actions=tuple(moves))
    trajectories=[];wins=losses=draws=0
    for g in games:
        alive=set(g["env"].players_alive());seat=g["seat"]
        reward=1. if alive=={seat} else -1. if seat not in alive else 0.
        if reward==1:wins+=1
        elif reward==-1:losses+=1
        else:draws+=1
        if g["rows"]:trajectories.append((g["rows"],reward))
        for a in g["agents"]:
            if hasattr(a,"tag"):_game_memory.pop(a.tag,None)
    return trajectories,dict(wins=wins,losses=losses,draws=draws,game_steps=sum(len(r) for r,_ in trajectories))

def update(net,ref,opt,trajectories,device,epochs=2,chunk=16):
    # Within-batch centered discounted terminal return. This is actor-only PPO,
    # not an actor-critic/GAE implementation.
    rewards=np.array([v for _,v in trajectories]);baseline=float(rewards.mean())
    chunks=[]
    for rows,r in trajectories:
        for i in range(0,len(rows),chunk):
            part=rows[i:i+chunk];adv=[(r-baseline)*(.997**(len(rows)-1-j)) for j in range(i,i+len(part))]
            chunks.append((part,adv))
    rng=random.Random(17);steps=0;losses=[]
    for _ in range(epochs):
        rng.shuffle(chunks)
        for part,adv in chunks:
            x=torch.cat([v[0] for v in part]).to(device);s=torch.cat([v[1] for v in part]).to(device);mask=torch.stack([v[2] for v in part]).to(device)
            y=torch.tensor([v[3] for v in part],device=device);old=torch.tensor([v[4] for v in part],device=device);adv=torch.tensor(adv,dtype=torch.float32,device=device)
            hc=tuple(v.to(device) for v in part[0][5]);rh=tuple(v.clone() for v in hc)
            # Truncated recurrent backpropagation through contiguous sequences.
            def actor(m,h):
                f=m.fc(torch.cat((m.conv(x),s),1));h,c=h;ls=[]
                for z in f:
                    h,c=m.mem_cell(z.unsqueeze(0),(h,c));ls.append(m.pi(h))
                return torch.cat(ls).masked_fill(~mask,-1e9)
            logits=actor(net,hc)
            with torch.no_grad():target=actor(ref,rh)
            dist=torch.distributions.Categorical(logits=logits);ratio=(dist.log_prob(y)-old).exp()
            kl=F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(target,dim=-1),reduction="batchmean")
            loss=-torch.minimum(ratio*adv,ratio.clamp(.9,1.1)*adv).mean()-.005*dist.entropy().mean()+.05*kl
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True);opt.step()
            steps+=1;losses.append(float(loss.detach()))
    return dict(optimizer_steps=steps,mean_loss=float(np.mean(losses)))

def main():
    p=argparse.ArgumentParser();p.add_argument("--base",type=Path,required=True);p.add_argument("--archive",type=Path,default=Path("league/models"));p.add_argument("--batches",type=int,default=100);p.add_argument("--batch-size",type=int,default=32);p.add_argument("--max-turns",type=int,default=400);p.add_argument("--seed",type=int,default=527000);p.add_argument("--device",choices=["cuda","cpu"],default="cuda");a=p.parse_args()
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA required; refusing silent CPU fallback")
    if a.batch_size<2 or a.batches<1:raise ValueError("Invalid batch settings")
    torch.manual_seed(a.seed);torch.set_num_threads(1)
    device=torch.device(a.device);net=load_net(a.base,device);ref=copy.deepcopy(net).eval()
    for p in ref.parameters():p.requires_grad_(False)
    opt=torch.optim.Adam(net.parameters(),lr=1e-5)
    # Use only immutable snapshots; keep original as a permanent opponent.
    paths=sorted(a.archive.glob("*.pt"),key=lambda p:p.stat().st_mtime)[-8:]
    pool=[load_net(p) for p in [a.base,*paths] if p.is_file()]
    hybrid,meta,_=load_checkpoint(ROOT/"training/checkpoints/neural/champion.pt",device="cpu")
    original=digest(a.base);games=steps=ticks=0;started=time.monotonic()
    for i in range(a.batches):
        tr,stats=rollout(net,a.base,pool,hybrid,meta,a.batch_size,a.seed+i*a.batch_size,a.max_turns,device)
        report=update(net,ref,opt,tr,device);games+=a.batch_size;steps+=report["optimizer_steps"];ticks+=stats["game_steps"]
        record=dict(batch=i+1,games=games,ticks=ticks,steps=steps,seed=a.seed,device=a.device,gpu=torch.cuda.get_device_name(0) if a.device=="cuda" else None,seconds=time.monotonic()-started,git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip(),**stats,**report)
        print(json.dumps(record),flush=True)
        if (i+1)%10==0 or i+1==a.batches:
            dest=save_snapshot(net,a.archive,a.base,record);print("SNAPSHOT",dest,flush=True)
    assert digest(a.base)==original
if __name__=="__main__":main()
