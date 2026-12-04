"""Prove the exact 11x11 adapter and sequence update on a synthetic fixture."""
import json,tempfile
from pathlib import Path
import torch
from snakenet import SnakeNet
from arena import ArenaAgent
from live_sequence import encode,loss_on_chunk
def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"base.pt";torch.save({"model":SnakeNet(ch=(32,64),squeeze=24,hid=256,mem=128,priv_ch=7).state_dict()},path)
        a=ArenaAgent(path);r=ArenaAgent(path);s={"id":"me","head":{"x":1,"y":1},"body":[{"x":1,"y":1}]*3,"health":95}
        opponents=[dict(s,id=str(i),head={"x":i+5,"y":7},body=[{"x":i+5,"y":7}]*3) for i in range(3)]
        raw={"turn":0,"game":{"map":"standard","ruleset":{"name":"standard","settings":{}}},"board":{"width":11,"height":11,"snakes":[s]+opponents,"food":[{"x":2,"y":1}],"hazards":[]},"you":s}
        x,sc,actions=a.observe(raw)
        assert x.shape==(1,9,13,13) and x[:,4].sum()>0 and abs(float(sc[0,0])-.95)<.001
        rows=encode(a,[{"state":raw,"move":actions[1]}],True)
        net=a.rt.net;before=net.pi.weight.detach().clone();opt=torch.optim.Adam(net.parameters(),lr=1e-4)
        loss,_,_=loss_on_chunk(net,r.rt.net,rows,tuple(torch.zeros(1,net.mem) for _ in range(2)),tuple(torch.zeros(1,net.mem) for _ in range(2)))
        opt.zero_grad();loss.backward();opt.step();assert not torch.equal(before,net.pi.weight)
        print("Standard 11x11 boundary encoding and recurrent update verified.")
if __name__=="__main__":main()
