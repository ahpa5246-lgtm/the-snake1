"""Download the explicitly attributed upstream pretrained model (not our own training)."""
import argparse
import hashlib
import pathlib
import urllib.request

URL = "https://raw.githubusercontent.com/dan13iel/battlesnakes-blackout-snakity-bot/a79782ca6e41bf9abd21f94a040e45647401f4e2/src/checkpoints_sampled/ckpt_ep88599.pt"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=pathlib.Path, default=pathlib.Path("checkpoints/ckpt_ep88599.pt"))
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    with urllib.request.urlopen(URL, timeout=120) as response, tmp.open("wb") as dest:
        while chunk := response.read(1024 * 1024):
            dest.write(chunk)
    if tmp.stat().st_size != 24116703:
        tmp.unlink()
        raise RuntimeError("Unexpected upstream checkpoint size")
    tmp.replace(args.output)
    print("Pretrained upstream checkpoint SHA256:", hashlib.sha256(args.output.read_bytes()).hexdigest())

if __name__ == "__main__":
    main()
