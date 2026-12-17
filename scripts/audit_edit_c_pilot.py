"""Read the run's serialized paired results without any ML dependencies."""
import json, math, statistics, sys
from pathlib import Path
source = Path(sys.argv[1])
data = json.loads(source.read_text())
rows = data["rows"]
assert len(rows) == 6
assert all(row["exact_undo_base_verified"] and row["recomputed_matches_independent_B"] for row in rows)
seen = set()
trials = []
for row in rows:
    assert len(row["trials"]) == 2
    for t in row["trials"]:
        key = (row["algorithm"], row["pair"]["id"], t["C_request"])
        assert key not in seen
        seen.add(key)
        x,y = (t["branches"][k] for k in ("stale", "fresh"))
        for endpoint in ("B", "B_paraphrase"):
            delta = [u[endpoint]["after_margin"]-u[endpoint]["before_margin"] for u in (x,y)]
            assert all(math.isclose(z,u[endpoint]["delta_margin"],abs_tol=1e-10) for z,u in zip(delta,(x,y)))
            assert math.isclose(delta[0]-delta[1], t[endpoint+"_response_difference"],abs_tol=1e-10)
        trials.append((key,x,y,t))
print("algorithm/pair/C | C stale/fresh | B before->after stale/fresh | delta change stale/fresh (diff) | B paraphrase diff | control generation changes")
for key,x,y,t in trials:
    signs = lambda v: "".join("Y" if v["B"][k+"_prefix"] else "N" for k in ("before","after"))
    cc = [sum(not r["same"] for r in u["controls"]) for u in (x,y)]
    print("/".join(key), x["C"]["after_prefix"],y["C"]["after_prefix"], signs(x),signs(y),
          f'{x["B"]["delta_margin"]:+.3f}/{y["B"]["delta_margin"]:+.3f} ({t["B_response_difference"]:+.3f})',
          f'{t["B_paraphrase_response_difference"]:+.3f}',cc,
          f'{statistics.mean(z["kl_before_after"] for z in x["controls"]):.4f}/{statistics.mean(z["kl_before_after"] for z in y["controls"]):.4f}')
print("C succeeds both:",sum(x["C"]["after_prefix"] and y["C"]["after_prefix"] for _,x,y,_ in trials))
print("Pre-B prefix both:",sum(x["B"]["before_prefix"] and y["B"]["before_prefix"] for _,x,y,_ in trials))
print("Rows with post-B disagreement:",sum(x["B"]["after_prefix"] != y["B"]["after_prefix"] for _,x,y,_ in trials))
if len(sys.argv) > 2:
    old = json.loads(Path(sys.argv[2]).read_text())
    print("Historical first 12 probe generation agreement (stale/fresh):")
    for row in rows:
        a = next(z for z in old["rows"] if (z["algorithm"],z["pair"]["id"]) == (row["algorithm"],row["pair"]["id"]))
        prev = [next(z["result"] for z in a["arms"] if z["method"]=="exact_rewind_stale_B"), a["reference_B_only"]]
        tally=[]
        for key,p in zip(("stale","fresh"),prev):
            current={q["id"]:q["generated_ids"] for q in row["pre_B"][key]["probes"]}
            tally.append(sum(q["generated_ids"]==current[q["id"]] for q in p["probes"]))
        print(row["algorithm"], row["pair"]["id"], tally)
