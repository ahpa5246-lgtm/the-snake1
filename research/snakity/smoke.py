"""Exercise an actual recurrent forward pass and checkpoint reload."""
from pathlib import Path
import tempfile
import torch
from snakenet import SnakeNet
from adapter import RecurrentAgent

def run():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "smoke.pt"
        net = SnakeNet(ch=(32,64), squeeze=24, hid=256, mem=128, priv_ch=7)
        torch.save({"model": net.state_dict()}, path)
        a = RecurrentAgent(path)
        snake = {"id":"me","head":{"x":7,"y":7},"body":[{"x":7,"y":7},{"x":7,"y":6},{"x":7,"y":5}],"health":100}
        raw = {"turn":0,"board":{"width":15,"height":15,"snakes":[snake],"food":[{"x":8,"y":7}]},"you":snake}
        move = a.choose(raw)
        assert move in {"up","down","left","right"}
        assert a.choose(raw) == move and a.model.t == 1
        raw["turn"] = 1
        a.choose(raw)
        assert a.model.t == 2
        print("Recurrent checkpoint, inference, and turn memory smoke passed.")

if __name__ == "__main__":
    run()
