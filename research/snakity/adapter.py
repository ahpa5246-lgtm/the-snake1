"""Blackout-only adapter for the recurrent policy. Each match owns its memory."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import runtime_model as rt

class RecurrentAgent:
    def __init__(self, checkpoint, device="cpu", net=None, record_history=True):
        self.model = rt.model(str(checkpoint), str(HERE / "model_config.json"), device=device, net=net)
        self.seats = {}
        self.last_turn = -1
        self.last_move = None
        self.record_history=record_history

    def choose(self, raw):
        board, you = raw["board"], raw["you"]
        if (board["width"], board["height"]) != (15, 15):
            raise ValueError("Recurrent policy is restricted to 15x15")
        turn = int(raw["turn"])
        if turn == self.last_turn:
            return self.last_move
        if turn < self.last_turn:
            raise ValueError("Out of order turn")
        gap=turn!=self.last_turn+1
        if gap:
            self.model.reset()
            self.model.t=turn
        if not self.seats:
            self.seats[you["id"]] = 0
        for snake in sorted(board["snakes"], key=lambda s: s["id"]):
            if snake["id"] not in self.seats and len(self.seats) < 4:
                self.seats[snake["id"]] = len(self.seats)
        def point(p):
            if not isinstance(p, dict) or not (0 <= p.get("x", -1) < 15 and 0 <= p.get("y", -1) < 15):
                return None
            return p["x"], 14-p["y"]
        head = point(you["head"])
        body = [point(p) for p in you["body"]]
        if head is None or any(p is None for p in body):
            raise ValueError("Own body must be fully visible")
        occ, heads = {}, set()
        for snake in board["snakes"]:
            k = self.seats.get(snake["id"])
            if k is None:
                continue
            for p in snake["body"]:
                q = point(p)
                if q is not None:
                    occ[q] = k
            q = point(snake.get("head"))
            if k and q is not None:
                heads.add(q)
        if gap and len(body)>1:
            self.model.prev_head=next((p for p in body[1:] if p!=head),None)
        food = {q for p in board["food"] if (q := point(p)) is not None}
        cells = np.zeros((len(self.model.view_offsets), 3), dtype=np.int32)
        cells[:, 0] = -1
        hx, hy = head
        for i, (dx, dy) in enumerate(self.model.view_offsets):
            q = hx+int(dx), hy+int(dy)
            if 0 <= q[0] < 15 and 0 <= q[1] < 15:
                cells[i] = (occ.get(q, -1), q in food, q in heads)
        apple = next((point(p) for p in board["food"] if turn > 0 and p.get("spawn_turn") == turn), None)
        self.last_move = self.model(cells, apple, head, body, health=you["health"])
        self.last_turn = turn
        if not self.record_history:self.model.log.clear()
        return self.last_move
