"""Use independent, unmodified opponents through the official rules CLI.
No invented scores, no remote public services; all URLs must be loopback.
"""
import argparse,json,random,subprocess,tempfile,statistics,gzip,re,hashlib
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

def validate_url(url):
    if urlsplit(url).hostname not in ("127.0.0.1","localhost","::1"):raise ValueError("Use local opponent servers only")
    with urlopen(url.rstrip("/")+"/",timeout=15) as res:
        data=json.load(res)
        if str(data.get("apiversion"))!="1":raise ValueError("Not a Battlesnake endpoint")
    return data

def play(cli,seed,seats,evidence=None):
    with tempfile.TemporaryDirectory() as td:
        output=Path(td)/"game.jsonl"
        cmd=[cli,"play","-W","11","-H","11","-g","standard","-m","standard","-t","500","-r",str(seed),"-o",str(output)]
        for name,url in seats:cmd+=["-n",name,"-u",url]
        proc=subprocess.run(cmd,capture_output=True,text=True,timeout=1200)
        if proc.returncode:raise RuntimeError(proc.stderr[-2000:])
        lines=output.read_text().splitlines();res=json.loads(lines[-1])
        if not {"winnerName","isDraw"}<=res.keys():raise RuntimeError("Missing official outcome")
        names={n for n,u in seats}
        if not res["isDraw"] and res["winnerName"] not in names:raise RuntimeError("Unknown official winner")
        raw=output.read_bytes();sha=hashlib.sha256(raw).hexdigest()
        log=proc.stdout+"\n"+proc.stderr
        failures=[s for s in log.splitlines() if re.search(r"Request to .* failed|Failed to (?:parse|read|decode)|invalid move|Error communicating with server|Bad HTTP status",s,re.I)]
        if evidence is not None:
            evidence.mkdir(parents=True,exist_ok=True)
            with gzip.open(evidence/(sha+".jsonl.gz"),"wb") as f:f.write(raw)
            (evidence/(sha+".log")).write_text(log)
        return dict(seed=seed,seats=[n for n,_ in seats],winner=None if res["isDraw"] else res["winnerName"],frames=len(lines)-2,sha256=sha,engine_result=res,request_failures=len(failures))

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,required=True);p.add_argument("--cli",default="battlesnake");p.add_argument("--pairs",type=int,default=100);p.add_argument("--seed",type=int,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    cfg=json.loads(a.config.read_text());required={"shapeshifter","snork","bombastic-bob"}
    if not required<=set(cfg["opponents"]):raise ValueError("Required independent opponents absent")
    endpoints={**cfg["opponents"],"candidate":cfg["candidate"],"champion":cfg["champion"]};infos={k:validate_url(v) for k,v in endpoints.items()}
    if len(set(endpoints.values()))!=len(endpoints):raise ValueError("Distinct endpoints required")
    rng=random.Random(a.seed);a.output.mkdir(parents=True,exist_ok=True);report={}
    with (a.output/"official.jsonl").open("x") as log:
        for name,url in cfg["opponents"].items():
            results={k:[] for k in ("candidate","champion")}
            for i in range(a.pairs):
                seed=a.seed+i
                for k in results:
                    seats=[(k,endpoints[k]),(name,url)]
                    if i%2:seats.reverse()
                    row=play(a.cli,seed,seats,a.output/'raw');
                    if row['request_failures']:raise RuntimeError('Official engine reported a request failure; inspect raw log, no valid strength conclusion')
                    log.write(json.dumps(row)+"\n");log.flush();results[k].append(int(row["winner"]==k))
            diffs=[x-y for x,y in zip(results["candidate"],results["champion"])]
            boot=sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(3000))
            report[name]=dict(candidate_win_rate=statistics.mean(results["candidate"]),champion_win_rate=statistics.mean(results["champion"]),ci95=[boot[75],boot[2924]],games=2*a.pairs)
        # Independent calibration: the supposed strong opponents must beat a third-party safe-random baseline.
        for name in ("shapeshifter","snork"):
            rows=[]
            for i in range(a.pairs):
                seats=[(name,endpoints[name]),("bombastic-bob",endpoints["bombastic-bob"])]
                if i%2:seats.reverse()
                row=play(a.cli,a.seed+900000+i,seats,a.output/'raw');
                if row['request_failures']:raise RuntimeError('Opponent calibration invalid: request failure')
                log.write(json.dumps(row)+"\n");log.flush();rows.append(int(row["winner"]==name))
            report[name]["calibration_win_rate"]=statistics.mean(rows)
    report["review_eligible"]=all(report[k]["ci95"][0]>=-.05 and report[k]["calibration_win_rate"]>=.7 for k in ("shapeshifter","snork")) and any(report[k]["ci95"][0]>0 for k in ("shapeshifter","snork"))
    (a.output/"official-report.json").write_text(json.dumps(dict(results=report,endpoint_info=infos,production_promoted=False),indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
