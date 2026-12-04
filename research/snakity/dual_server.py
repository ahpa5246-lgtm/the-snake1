"""Dual-size experimental Battlesnake HTTP service. Does not replace production."""
import hashlib, logging, os, sys, threading, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import torch
from adapter import RecurrentAgent,rt
from arena import compatible
from standard11 import StandardAgent
from main import GameState,on_start,on_move,on_end,_resident_memory_mb
from server import LiveReplayMiddleware
log=logging.getLogger(__name__)
torch.set_num_threads(1)
PATH=Path(os.getenv("SNAKITY_CHECKPOINT",str(HERE/"checkpoints/ckpt_ep88599.pt")))
EXPECTED="3e0939660e66dc11914091e68d1b2883b6578e50c149cb0421aa52ab79128d25"
if hashlib.sha256(PATH.read_bytes()).hexdigest()!=EXPECTED:raise RuntimeError("Original checkpoint hash mismatch")
NET=rt.model(str(PATH),str(HERE/"model_config.json"),device="cpu").net
# Warm up the Numba observation functions before handling competitive requests.
def fixture(size):
    snake={"id":"warm","head":{"x":size//2,"y":size//2},"body":[{"x":size//2,"y":size//2}]*3,"health":100}
    return {"turn":0,"game":{"id":"warm","map":"standard","ruleset":{"name":"standard","settings":{}}},"board":{"width":size,"height":size,"snakes":[snake],"food":[],"hazards":[]},"you":snake}
StandardAgent(PATH,NET).choose(fixture(11));RecurrentAgent(PATH,net=NET).choose(fixture(15))
app0=FastAPI(); games={}; lock=threading.RLock()
def mode(raw):
    if compatible(raw):return "standard11"
    b=raw["board"];settings=raw["game"]["ruleset"].get("settings",{})
    if (b["width"],b["height"])==(15,15) and settings.get("viewRadius")==5 and len(b["snakes"])<=4 and not b.get("hazards"):return "blackout15"
    return "fallback"
def prune():
    now=time.monotonic()
    for key,(_,_,t) in list(games.items()):
        if now-t>1800:games.pop(key,None)
    while len(games)>=128:games.pop(min(games,key=lambda k:games[k][2]),None)
@app0.get("/")
def info():return {"apiversion":"1","author":"Moses Staff / Snakity MIT","color":"#7a35c9","head":"default","tail":"default","version":"recurrent-dual-1"}
@app0.get("/healthz")
def health():return {"status":"ok","checkpoint_sha256":EXPECTED,"modes":["standard11","blackout15"],"games":len(games),"rss_mb":_resident_memory_mb()}
@app0.post("/start")
def start(state:GameState):
    raw=state.model_dump();key=raw["game"]["id"]
    with lock:
        m=mode(raw)
        # A delayed or retried /start must not discard already accumulated memory.
        if key not in games:
            prune()
            if m!="fallback":games[key]=(m,StandardAgent(PATH,NET) if m=="standard11" else RecurrentAgent(PATH,net=NET),time.monotonic())
    return on_start(state)
@app0.post("/move")
def move(state:GameState):
    raw=state.model_dump();key=raw["game"]["id"]
    with lock:
        m=mode(raw)
        try:
            if m=="fallback":return on_move(state)
            if key not in games and (raw["turn"]==0 or m=="standard11"):
                prune();games[key]=(m,StandardAgent(PATH,NET) if m=="standard11" else RecurrentAgent(PATH,net=NET),time.monotonic())
            if key not in games or games[key][0]!=m:return on_move(state)
            _,agent,_=games[key]
            direction=agent.choose(raw);games[key]=(m,agent,time.monotonic())
            return JSONResponse({"move":direction})
        except Exception:
            log.exception("Recurrent policy failed; tactical fallback");games.pop(key,None)
            return on_move(state)
@app0.post("/end")
def end(state:GameState):
    with lock:games.pop(state.model_dump()["game"]["id"],None)
    return on_end(state)
app=LiveReplayMiddleware(app0)
