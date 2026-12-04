"""Separate 11x11 Standard transfer policy; never modify the 15x15 Blackout model."""
import sys
from pathlib import Path
import numpy as np
import torch
from adapter import rt
import obsmem as om
import snakenet as sn

DIRECTIONS=("up","down","left","right")
DELTA={"up":(0,1),"down":(0,-1),"left":(-1,0),"right":(1,0)}

def compatible(raw, initial=False):
    b=raw.get("board",{}); game=raw.get("game",{}); rules=game.get("ruleset",{})
    return (b.get("width"),b.get("height"))==(11,11) and rules.get("name")=="standard" and game.get("map","standard") in ("standard","",None) and rules.get("settings",{}).get("viewRadius") is None and not b.get("hazards") and 1<=len(b.get("snakes",[]))<=4 and (not initial or len(b["snakes"]) in (2,3,4))

def known_death(raw,move):
    h=raw["you"]["head"]; dx,dy=DELTA[move]; q=(h["x"]+dx,h["y"]+dy)
    if not (0<=q[0]<11 and 0<=q[1]<11): return True
    # Ignore the final tail slot: it may vacate; duplicated tail stays blocked.
    for s in raw["board"]["snakes"]:
        if q in {(p["x"],p["y"]) for p in s["body"][:-1] if isinstance(p,dict)}: return True
    return False

class ArenaAgent:
    def __init__(self,path,net=None):
        self.rt=rt.model(str(path),str(Path(__file__).with_name("model_config.json")),device="cpu",net=net)
        self.reset()
    def reset(self):
        self.rt.reset(); self.seats={}; self.turn=-1; self.last_move=None
    def observe(self,raw):
        if not compatible(raw): raise ValueError("Not compatible 11x11 Standard")
        turn=int(raw["turn"])
        if turn!=self.turn+1: raise ValueError("Incomplete or repeated trajectory")
        self.turn=turn
        b,y=raw["board"],raw["you"]
        self.seats.setdefault(y["id"],0)
        for s in sorted(b["snakes"],key=lambda s:s["id"]):
            if s["id"] not in self.seats and len(self.seats)<4: self.seats[s["id"]]=len(self.seats)
        # Embed into a 15x15 canvas; mark actual 11x11 walls explicitly below.
        def p(v): return (int(v["x"])+2,12-int(v["y"]))
        h=p(y["head"]); body=[p(v) for v in y["body"]]
        occ={p(v):self.seats[s["id"]] for s in b["snakes"] for v in s["body"]}
        heads={p(s["head"]) for s in b["snakes"]}
        food={p(v) for v in b["food"]}
        cells=np.zeros((len(self.rt.view_offsets),3),dtype=np.int32); cells[:,0]=-1
        for i,(dx,dy) in enumerate(self.rt.view_offsets):
            q=(h[0]+int(dx),h[1]+int(dy))
            if 2<=q[0]<=12 and 2<=q[1]<=12: cells[i]=(occ.get(q,-1),q in food,q in heads)
        # Derive initial heading from body when possible, otherwise face inward.
        if turn==0:
            neck=next((v for v in body[1:] if v!=h),None)
            if neck is None:
                dx,dy=7-h[0],7-h[1]
                neck=(h[0]-(1 if dx>0 else -1),h[1]) if abs(dx)>abs(dy) else (h[0],h[1]-(1 if dy>0 else -1))
            self.rt.prev_head=neck
        self.rt.t=turn
        self.rt._ingest(cells,None,h,body,y["health"])
        x,s=self.rt._obs()
        rot=int(self.rt.rot[0,0])
        offsets=om.ROT_OFF[rot]
        wall=torch.from_numpy((h[0]+offsets[:,:,0]<2)|(h[0]+offsets[:,:,0]>12)|(h[1]+offsets[:,:,1]<2)|(h[1]+offsets[:,:,1]>12))
        x[:,:,wall]=0; x[:,om.OFFBOARD,wall]=1
        s[:,0]=float(y["health"])/100
        actions=[DIRECTIONS[int(sn.INV_ROT_ACTION[rot,om.ACT3_TO_CANON[a]])] for a in range(3)]
        return x,s,actions
    @torch.no_grad()
    def choose(self,raw):
        if int(raw["turn"])==self.turn and self.last_move is not None: return self.last_move
        x,s,actions=self.observe(raw)
        logits,_,self.rt.hc=self.rt.net(x,s,self.rt.hc,priv=None)
        safe=[i for i,m in enumerate(actions) if not known_death(raw,m)]
        pool=safe or list(range(3))
        self.last_move=actions[max(pool,key=lambda i:float(logits[0,i]))]
        return self.last_move
