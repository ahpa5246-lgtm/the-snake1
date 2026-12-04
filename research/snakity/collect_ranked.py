"""Fetch completed real matches from recurrent service into durable SQLite.
Game IDs are unique; malformed, test, and incompatible trajectories are not training data.
"""
import argparse,json,sqlite3,hashlib
from pathlib import Path
from urllib.request import urlopen,Request
from arena import compatible

def main():
    p=argparse.ArgumentParser();p.add_argument("--db",type=Path,default=Path("league/live.sqlite"));p.add_argument("--output",type=Path,default=Path("league/live-replays.json"));p.add_argument("--url",default="https://the-snake1-recurrent.onrender.com/learning/replays");a=p.parse_args()
    a.db.parent.mkdir(parents=True,exist_ok=True)
    req=Request(a.url,headers={"User-Agent":"Snake1-League-Collector/1.0"})
    with urlopen(req,timeout=90) as f:payload=json.load(f)
    db=sqlite3.connect(a.db);db.execute("CREATE TABLE IF NOT EXISTS games(id TEXT PRIMARY KEY, payload TEXT NOT NULL, split TEXT NOT NULL)")
    stats={"received":0,"imported":0,"incompatible":0,"untrusted_source":0,"incomplete":0}
    for g in payload.get("games",[]):
        stats["received"]+=1;events=g.get("events",[]);moves=[e for e in events if e.get("type")=="move"]
        if not moves or events[-1].get("type")!="end":stats["incomplete"]+=1;continue
        raw=moves[0].get("state",{});source=str(raw.get("game",{}).get("source","")).lower()
        # Fail closed: only explicitly identified ranked games. Inspect source distribution in report.
        stats["source:"+source]=stats.get("source:"+source,0)+1
        if source not in ("league","ladder","leaderboard","arena","tournament","ranked"):stats["untrusted_source"]+=1;continue
        if not compatible(raw,initial=True):stats["incompatible"]+=1;continue
        ids=[e.get("turn") for e in moves]
        if sorted(set(ids))!=list(range(max(ids)+1)):stats["incomplete"]+=1;continue
        gid=events[-1].get("game_id")
        if not gid:stats["incomplete"]+=1;continue
        split="holdout" if int(hashlib.sha256(gid.encode()).hexdigest(),16)%5==0 else "train"
        cur=db.execute("INSERT OR IGNORE INTO games VALUES(?,?,?)",(gid,json.dumps(g),split));stats["imported"]+=cur.rowcount
    db.commit()
    # Export all accepted games; retain permanent split in SQLite. Training consumer uses only train split.
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for split in ("train","holdout"):
        path=a.output.with_name(a.output.stem+"-"+split+".json");tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"games":[json.loads(v[0]) for v in db.execute("SELECT payload FROM games WHERE split=? ORDER BY id",(split,))]}));tmp.replace(path)
    stats["stored"]=db.execute("SELECT count(*) FROM games").fetchone()[0];print(json.dumps(stats,sort_keys=True))
if __name__=="__main__":main()
