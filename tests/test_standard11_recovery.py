# Regression coverage for the Standard11 recurrent-state adapter.
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "snakity"))
from standard11 import StandardAgent


class FixedNetwork:
    def __call__(self, x, scal, hc, priv=None):
        return torch.tensor([[0.0, 5.0, 1.0]]), None, ("new-h", "new-c")


def make_agent(turn: int, last_move: str):
    agent = object.__new__(StandardAgent)
    agent.turn = turn
    agent.last_move = last_move
    agent.rt = SimpleNamespace(prev_head=None, hc=None, net=FixedNetwork())

    def reset():
        agent.turn = -1
        agent.last_move = None
        agent.rt.prev_head = None
        agent.rt.hc = None

    def observe(raw):
        # Mirror ArenaAgent's strict sequential-turn invariant.
        assert int(raw["turn"]) == agent.turn + 1
        agent.turn = int(raw["turn"])
        return torch.zeros((1, 1)), torch.zeros((1, 1)), ["up", "down", "left"]

    agent.reset = reset
    agent.observe = observe
    return agent


def raw_state(turn: int):
    body = [{"x": 5, "y": 5}, {"x": 5, "y": 4}, {"x": 5, "y": 3}]
    return {
        "turn": turn,
        "you": {"head": body[0], "body": body},
        "board": {"snakes": [], "food": []},
    }


class StandardRequestRecoveryTests(unittest.TestCase):
    def test_stale_turn_is_recomputed_instead_of_reusing_a_future_move(self):
        agent = make_agent(turn=4, last_move="right")

        with patch("standard11.allowed_actions", return_value=[1]):
            move = agent.choose(raw_state(turn=2))

        self.assertEqual(move, "down")
        self.assertEqual(agent.turn, 2)
        self.assertEqual(agent.rt.prev_head, (7, 8))

    def test_exact_duplicate_turn_reuses_its_cached_move(self):
        agent = make_agent(turn=2, last_move="left")

        def unexpected_observe(_raw):
            raise AssertionError("An exact duplicate should be idempotent")

        agent.observe = unexpected_observe
        self.assertEqual(agent.choose(raw_state(turn=2)), "left")


if __name__ == "__main__":
    unittest.main()
