"""Local-only checkpoint HTTP test endpoint for official CLI, no production side effects."""
import argparse,time,threading
from pathlib import Path
import torch
from fastapi import FastAPI,Request
import uvicorn
from standard11 import StandardAgent
from train_standard_gpu import load_net,digest,create_env,raw_state
import hisss
def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--port",type=int,required=True);a=p.parse_args()
    torch.set_num_threads(1);net=load_net(a.checkpoint);games={};lock=threading.Lock();app=FastAPI();sha=digest(a.checkpoint)
    # Compile the encoder and execute neural inference before advertising readiness.
    warm=create_env(hisss,12,2);StandardAgent(a.checkpoint,net).choose(raw_state(hisss,warm,0))
    @app.get("/")
    def info():return dict(apiversion="1",author="local league",version=sha[:12])
    @app.post("/start")
    async def start(req:Request):
        raw=await req.json()
        with lock:games.setdefault(raw["game"]["id"],StandardAgent(a.checkpoint,net))
        return {}
    @app.post("/move")
    async def move(req:Request):
        raw=await req.json();key=raw["game"]["id"]
        with lock:
            if key not in games:games[key]=StandardAgent(a.checkpoint,net)
            return {"move":games[key].choose(raw)}
    @app.post("/end")
    async def end(req:Request):
        raw=await req.json()
        with lock:games.pop(raw["game"]["id"],None)
        return {}
    uvicorn.run(app,host="127.0.0.1",port=a.port)
if __name__=="__main__":main()
