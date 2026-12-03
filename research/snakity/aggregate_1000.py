"""Validate all 500 mirrored pairs before reporting any decision."""
import argparse, json, random, statistics
from pathlib import Path
def mean(v): return statistics.mean(v)
def summarize(rows):
    out={"games":len(rows),"capped":sum(r["capped"] for r in rows)}
    for k in ("candidate","baseline"):
        s=[r[k] for r in rows]
        t=sorted(v for r in s for v in r["latency_ms"])
        out[k]=dict(win_rate=mean([x["won"] for x in s]),mean_points=mean([x["points"] for x in s]),
                    mean_survival=mean([x["survival"] for x in s]),early_deaths=sum(x["early_death"] for x in s),
                    invalid=sum(x["invalid"] for x in s),over_budget=sum(x["over_budget"] for x in s),
                    moves=len(t),p95_ms=t[max(0,int(.95*len(t))-1)] if t else None,
                    neural_inferences=sum(x["neural_inferences"] or 0 for x in s))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--output",type=Path,default=Path("report.json"));a=p.parse_args()
    parts=[json.loads(f.read_text()) for f in sorted(a.directory.rglob("shard-*.json"))]
    assert len(parts)==10 and {p["shard"] for p in parts}==set(range(10)), "Missing shard"
    assert all(len(p["matches"])==100 for p in parts), "Incomplete shard"
    for k in ("candidate_sha256","baseline_sha256"):
        assert len({p[k] for p in parts})==1, "Mixed checkpoints"
    rows=[r for p in parts for r in p["matches"]]
    pairs={i:[] for i in range(500)}
    for r in rows: pairs[r["index"]].append(r)
    for i,pair in pairs.items():
        assert len(pair)==2 and pair[0]["seed"]==pair[1]["seed"]==981000+i
        assert pair[0]["candidate_slot"]==pair[1]["baseline_slot"] and pair[0]["baseline_slot"]==pair[1]["candidate_slot"]
    # Bootstrap paired blocks within each predeclared opponent/food stratum.
    groups=[[mean([r["candidate"]["points"]-r["baseline"]["points"] for r in pairs[i]]) for i in range(500) if i%10==g] for g in range(10)]
    rng=random.Random(941)
    draws=sorted(mean([mean(rng.choices(g,k=len(g))) for g in groups]) for _ in range(5000))
    ci=[draws[125],draws[4874]]
    summary=summarize(rows)
    summary.update(candidate_sha256=parts[0]["candidate_sha256"],baseline_sha256=parts[0]["baseline_sha256"],
                   paired_points_delta=mean([mean(g) for g in groups]),bootstrap_95_ci=ci,
                   strata={str(g):summarize([r for r in rows if r["index"]%10==g]) for g in range(10)},
                   limitations=["Approximate Blackout masking, not official contest engine configuration",
                    "Food respawn RNG in hisss not guaranteed identical across mirrors; fixed-start seeds are paired",
                    "Capped survivors split placement points; latency measured on GitHub runner, not production",
                    "No training or production promotion"])
    summary["evidence_of_improvement"]=bool(ci[0]>0 and summary["candidate"]["win_rate"]>=summary["baseline"]["win_rate"] and summary["candidate"]["invalid"]==0 and summary["candidate"]["p95_ms"]<=200 and summary["baseline"]["neural_inferences"]>0)
    a.output.write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!="strata"},indent=2))
if __name__=="__main__":main()
