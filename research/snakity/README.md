# Recurrent Blackout research track

Source: [Dan13iel / Snakity](https://github.com/dan13iel/battlesnakes-blackout-snakity-bot/tree/a79782ca6e41bf9abd21f94a040e45647401f4e2), MIT; see LICENSE. The game simulator, observation memory, CNN/LSTM actor-critic, runtime and PPO trainer are adapted from that project. This is an experimental branch, not a claim of stronger production performance. No production champion is replaced.

Run from this directory:
```sh
pip install -r requirements.txt
python smoke.py
# Optional transfer learning from the published competition checkpoint:
python bootstrap.py
# Train further; omit bootstrap.py to train from scratch:
SNAKE1_BATCH=100 SNAKE1_ROLLOUTS=1000 SNAKE1_MAX_TURNS=300 python basic_rl.py
```
Run on a GPU (e.g. a Kaggle notebook), keep checkpoints and pool in persistent storage using SNAKE1_CHECKPOINT_DIR. Each invocation adds rollouts to the latest saved checkpoint. Batch size must be even. The curriculum starts with safe random opponents when the pool is empty; successful models enter a historical pool, PFSP enabled by default. The optional ExIT teacher is disabled rather than silently assuming an external service. The published checkpoint is third-party trained, not evidence of our own training.

The upstream simulator has documented rule differences. The smoke test is only a regression check. A held-out match benchmark against the current production policy on a conformant engine, validation of Blackout information masking and latency, and manual promotion are required before deployment.

## Paired regression benchmark

From the repository root, install both requirements-training.txt and research/snakity/requirements.txt, then run `python research/snakity/benchmark.py --candidate research/snakity/checkpoints/ckpt_ep88599.pt --seeds 32`. Mirrored seats, two tactical opponents, radius-five observations, wins/survival/latency/invalid actions. Fixed food without respawning is not equivalent to official competition. No automatic promotion.
