# Snake1 League Lab — local GPU first
## Reproducible setup
Linux or WSL2 recommended. Clone the research/recurrent-blackout branch; install Git, Python 3.12, a working NVIDIA driver and CUDA PyTorch from https://pytorch.org/get-started/locally/ into .venv. Do not use the Render CPU requirements.txt for training. Run:
```bash
git clone --branch research/recurrent-blackout https://github.com/ahpa5246-lgtm/the-snake1.git
cd the-snake1
python3 -m venv .venv
# Install the CUDA wheel selected on the official PyTorch page, using .venv/bin/python -m pip.
.venv/bin/python -m pip install numpy numba hisss fastapi uvicorn pydantic httpx
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
SNAKE_BATCHES=2 SNAKE_BATCH_SIZE=8 bash research/snakity/league.sh train
```
Measure steps/s, GPU utilization and VRAM before increasing batches. CPU simulation/encoding can bottleneck; 28 GB is capacity, not throughput. Kaggle fallback uses the same script on CUDA, export the complete league/models archive and SQLite state before session expiry. On-policy 11x11 trainer uses actor-only clipped PG with truncated LSTM sequences and a KL anchor (not full original PPO critic). Opponents include frozen snapshots and old hybrid. The original 15x15 file never changes. CPU smoke is not GPU evidence.

## Scheduling
After local smoke, run bash research/snakity/install_schedule.sh. Uses local cron clock, Thursday 02:00, collector every 10 min, training 20:00 other days. Set machine timezone as desired and ensure WSL/cron stays alive; missed jobs are not automatically caught up. Training and weekly share a lock. Local files under league/ should be backed up privately; do not commit replay or large model files. New models are content-addressed and never overwrite each other. Keep league/champion.path only for a reviewed checkpoint. Original checkpoint is initial champion.

## Tournament
8000 round-robin selection games, followed by 2000 fresh gate games vs champion, paired initial positions. All archived models included, plus incumbent hybrid. A small population with fewer than three distinct recurrent snapshots cannot pass the mixed-player gate. Hisss RNG for food not guaranteed seeded; initial conditions are deterministic. No winner invented when capped. Internal result is not proof of platform performance. Raw logs and report in league/reports. Use new seeds per week; never tune on final held-out data. The internal winner is a recommendation, not production release.

## Independent opponents and official engine
See opponents.lock.json. Use official Snake Zoo with Docker, pinned zoo manifest checkout, and run snork and bombastic-bob. Record actual cloned opponent commit IDs and Docker image digests because Zoo manifests can refer to moving refs. Build Shapeshifter from the pinned upstream checkout with cargo build --release --bin shapeshifter --features prod. PORT=8080 target/release/shapeshifter. Original README claims two elite tournament wins in 2022; Snork's documented Flood agent got second in Winter Classic 2021, not necessarily the Zoo default. Run them locally; do not use public servers for load testing.
Install official Rules CLI from pinned git checkout, go build -o battlesnake ./cli/battlesnake/main.go. Arena Rust engine parity still requires separate audit. Start two local_checkpoint_server.py processes with --checkpoint <selected model> and --port 8101/8102. Build config JSON with candidate, champion URLs and opponents object containing shapeshifter, snork, bombastic-bob local URLs. Run official_gate.py --config config.json --pairs 100 --seed <new integer> --output league/reports/official-unique. Actual official result JSON parsed, no self-generated winners. Calibration against independent safe random, CI against strong opponents. Official gate is manual and must pass before promotion; no deployment code. Strong opponent execution/timeouts need inspection; not a verified win until actually run.

## Live replays
collect_ranked.py downloads recurrent server completed replay export and deduplicates in SQLite, deterministic game-ID holdout. Reject non-Standard11 and unknown game sources; inspect source distribution before relaxing. Collector cannot preserve games lost on Render restart while local machine off; Cloudflare still only monitors recurrent uptime, not durable recurrent replay storage. live_adapt_ranked.py trains a separate conservative auxiliary candidate from unused accepted ranked games, not fake PPO from off-policy logs; permanent holdout excluded. A winning demonstration is not proof of a good action. Do not promote on training loss/accuracy.
## Verification policy
Read original source, preregister criteria, record hash, raw results and uncertainty; no claims without logs. Inspired by OpenSpiel empirical game evaluation, rliable stratified bootstrap, and Superpowers verification-before-completion. Not imported as dependencies. Current pilot does not claim completion of 10k, GPU training, or independent-opponent tournaments.


## Archive growth and timing
The 8,000-game phase uses a rotating round-robin prefix when the archive is too large for a full all-pairs grid. All entrants receive scheduled games, but all-pairs coverage is explicitly reported and the run refuses an archive too large for meaningful coverage under the budget. No checkpoints are deleted. The official gate retains compressed raw official game files and CLI logs and rejects reported request failures rather than silently counting them as strength. CI artifacts retain experimental weights for the GitHub retention period; permanent archive lives on the local machine.
