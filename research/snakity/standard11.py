"""Standard11 full-observation adapter, keeping every pretrained parameter intact."""
from arena import ArenaAgent, known_death, DELTA
import torch
import numpy as np
import obsmem as om

class StandardAgent(ArenaAgent):
    def observe(self,raw):
        x,s,actions=super().observe(raw)
        m=self.rt; b=raw["board"]; you=raw["you"]
        # Rebuild true world-frame information only in Standard, where all cells are visible.
        m.mem_occ[0,0].fill(om.M_UNKNOWN);m.mem_food[0,0].fill(0);m.mem_head[0,0].fill(0)
        m.mem_occ[0,0,2:13,2:13]=om.M_EMPTY
        m.mem_age[0,0,2:13,2:13]=0
        for snake in b["snakes"]:
            if snake["id"]==you["id"]:continue
            sid=self.seats[snake["id"]]
            for p in snake["body"]:m.mem_occ[0,0,12-p["y"],p["x"]+2]=om.M_OPP
            h=snake["head"];m.mem_head[0,0,12-h["y"],h["x"]+2]=sid+1
            m.est_len[0,0,sid]=min(255,len(snake["body"]))
        for p in b["food"]:m.mem_food[0,0,12-p["y"],p["x"]+2]=1
        om.write_channels(m.board,m.food_g,m.headpos,m.tailord,m.mem_occ,m.mem_food,m.mem_head,m.mem_age,m.est_len,m.length,m.rot,om.ROT_OFF,m.obs_u8,m.scal_u8,min(m.t,255),0)
        x=om.dequantise(torch.from_numpy(m.obs_u8[:,0]))
        hx,hy=map(int,m.headpos[0,0]);off=om.ROT_OFF[int(m.rot[0,0])]
        wall=torch.from_numpy((hx+off[:,:,0]<2)|(hx+off[:,:,0]>12)|(hy+off[:,:,1]<2)|(hy+off[:,:,1]>12))
        x[:,:,wall]=0;x[:,om.OFFBOARD,wall]=1
        # Original checkpoint was trained with constant health input. Keep that
        # distribution, and use real health in the external survival guard.
        s[:,0]=1.
        return x,s,actions

    @torch.no_grad()
    def choose(self,raw):
        turn=int(raw["turn"])
        # Only an exact retry may reuse the cached move. An older out-of-order
        # request must be rebuilt from its own complete Standard board; returning
        # a move computed for a later turn can be illegal or strategically wrong.
        if turn==self.turn and self.last_move is not None:return self.last_move
        # After a lost request, stale request, or cold restart, rebuild Standard
        # observation from its complete board rather than failing the remainder.
        if turn!=self.turn+1:
            self.reset();self.turn=turn-1
            body=raw["you"]["body"];head=body[0]
            neck=next((p for p in body[1:] if p!=head),None)
            if neck is not None:self.rt.prev_head=(neck["x"]+2,12-neck["y"])
        x,s,actions=self.observe(raw)
        logits,_,self.rt.hc=self.rt.net(x,s,self.rt.hc,priv=None)
        pool=allowed_actions(raw,actions)
        self.last_move=actions[max(pool,key=lambda i:float(logits[0,i]))]
        return self.last_move


def allowed_actions(raw,actions):
    """Mask proven deaths and prefer an escape, preserving neural ranking."""
    from collections import deque
    you=raw["you"]; h=you["head"]; b=raw["board"]
    positions={i:(h["x"]+DELTA[a][0],h["y"]+DELTA[a][1]) for i,a in enumerate(actions)}
    food={(p["x"],p["y"]) for p in b["food"]}
    bodies={sn["id"]:tuple((p["x"],p["y"]) for p in sn["body"]) for sn in b["snakes"]}
    occupied={p for body in bodies.values() for p in body[:-1]}
    legal=[i for i,a in enumerate(actions) if not known_death(raw,a)
           and (you["health"]>1 or positions[i] in food)]
    if not legal:return list(range(len(actions)))
    def risk(i):
        q=positions[i]
        return any(sn["id"]!=you["id"] and len(sn["body"])>=len(you["body"])
                   and abs(q[0]-sn["head"]["x"])+abs(q[1]-sn["head"]["y"])==1
                   and q not in occupied
                   and (sn.get("health",100)>1 or q in food) for sn in b["snakes"])
    own=tuple((p["x"],p["y"]) for p in you["body"])
    fixed={p for sid,body in bodies.items() if sid!=you["id"] for p in body[:-2]}
    def can_escape(i):
        q=positions[i]; eats=q in food
        moved=(q,)+own[:-1]
        if eats:moved=moved+(moved[-1],)
        remaining=100 if eats else you["health"]-1
        blocked=set(moved[:-1])|fixed
        return any(0<=v[0]<11 and 0<=v[1]<11 and v not in blocked
                   and (remaining>1 or (v in food and v!=q))
                   for dx,dy in DELTA.values() for v in [(q[0]+dx,q[1]+dy)])
    escaping=[i for i in legal if can_escape(i)]
    uncontested=[i for i in legal if not risk(i)]
    pool=[i for i in uncontested if i in escaping] or uncontested or escaping or legal
    if you["health"]<=18 and food:
        def distance(i):
            start=positions[i]; seen={start}; queue=deque([(start,1)])
            while queue:
                (a,c),d=queue.popleft()
                if (a,c) in food:return d
                if d>=you["health"]:continue
                for dx,dy in DELTA.values():
                    q=(a+dx,c+dy)
                    if 0<=q[0]<11 and 0<=q[1]<11 and q not in seen and q not in occupied:
                        seen.add(q);queue.append((q,d+1))
            return 999
        distances={i:distance(i) for i in pool}
        if min(distances.values())>you["health"]:
            all_distances={i:distance(i) for i in legal}
            viable=[i for i in legal if all_distances[i]<=you["health"]]
            if viable:
                pool=viable;distances=all_distances
        best=min(distances[i] for i in pool)
        if best<=you["health"]:pool=[i for i in pool if distances[i]==best]
    return pool
