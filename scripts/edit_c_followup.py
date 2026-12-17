"""Cross fixed next-edit deltas and probe what is needed to retain B and C."""
import hashlib
import json
import sys
from pathlib import Path
import statistics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_c_pilot import main, phrase_prefix

GAINS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
BOOSTS = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0)
NEAR = {
    "geography": ("The capital of Italy is", "The capital of Portugal is",
                  "Germany's capital city is", "The capital of Japan is",
                  "The capital of Australia is", "The capital of Mexico is"),
    "language": ("The main language spoken in Portugal is", "The main language spoken in Argentina is",
                 "The official language of Austria is", "The main language spoken in Mexico is",
                 "The official language of Japan is", "The main language spoken in Greece is"),
}
FAR = ("Monday, Tuesday, Wednesday,", "1, 2, 3, 4,", "The opposite of hot is",
       "The opposite of up is", "The color of a ripe banana is", "The Earth revolves around the",
       "A piano has black and white", "A triangle has three", "January, February, March,",
       "The freezing point of water is", "On a bicycle there are two", "The largest planet is")

def followup(*, torch, model, tok, params, out, set_weights, states, b_factors, c_factors,
             algorithm, pair, c_name, c_req, pilot):
    if not (out / "followup_protocol.json").exists():
        (out / "followup_protocol.json").write_text(json.dumps({
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "gain_C": GAINS, "additional_gain_B": BOOSTS, "near": NEAR, "far": FAR,
            "selection": "Minimize abs(C gain - 1) + additional B gain among joint exact direct word-prefix successes. Tie: lower B gain, then lower C gain. Search first-token rank before checking six-token prefixes. No paraphrases or controls used in selection.",
            "scope": "Diagnostic grid with target feedback on the original six A/B fixtures and two C requests; not held-out policy performance."
        }, indent=2) + "\n")

    b = pair["B"]
    probes = {"B": b["prompt"].format(b["subject"]), "C": c_req["prompt"].format(c_req["subject"]),
              "A": pair["A"]["prompt"].format(pair["A"]["subject"])}
    targets = {"B": b["target_new"]["str"], "C": c_req["target_new"]["str"],
               "A": pair["A"]["target_new"]["str"]}
    for i, template in enumerate(("The capital city of {} is", "{} has its capital in",
                                   "The city that serves as the capital of {} is")):
        probes[f"B_para{i}"] = template.format(b["subject"])
        targets[f"B_para{i}"] = targets["B"]
    c_templates = (("The capital city of {} is", "{} has its capital in",
                     "The city that serves as the capital of {} is")
                   if c_name == "same_relation" else
                   ("The main language spoken in {} is", "People in {} primarily speak",
                    "The language most widely spoken in {} is"))
    for i, template in enumerate(c_templates):
        probes[f"C_para{i}"] = template.format(c_req["subject"])
        targets[f"C_para{i}"] = targets["C"]
    groups = {"geo": tuple(f"geo{i}" for i in range(len(NEAR["geography"]))),
              "lang": tuple(f"lang{i}" for i in range(len(NEAR["language"]))),
              "far": tuple(f"far{i}" for i in range(len(FAR)))}
    for group, prompts in zip(groups, (*NEAR.values(), FAR), strict=True):
        probes.update(zip(groups[group], prompts, strict=True))
    enc = {k: tok(s, return_tensors="pt")["input_ids"] for k, s in probes.items()}
    tgt = {k: tok.encode(v, add_special_tokens=False)[0] for k, v in targets.items()}
    names = tuple(next(iter(states.values())))
    updates = lambda factors: {n: torch.from_numpy(v["update"]) for n, v in factors.items()}
    bu = {k: updates(v) for k, v in b_factors.items()}
    cu = {k: updates(v) for k, v in c_factors.items()}

    def apply(path, source, c_gain=1., b_gain=0.):
        set_weights(states[path])
        with torch.no_grad():
            for n in names:
                if n in cu[source] and c_gain:
                    params[n].add_(cu[source][n], alpha=c_gain)
                if n in bu[path] and b_gain:
                    params[n].add_(bu[path][n], alpha=b_gain)

    def evaluate(keys, steps):
        output, distributions = {}, {}
        # Right padding does not affect the causal logits of shorter prompts.
        # For faithful greedy scoring every step gathers the actual last index.
        with torch.no_grad():
            seqs = [enc[k][0].tolist() for k in keys]
            initial = [len(seq) for seq in seqs]
            for i in range(steps):
                length = torch.tensor([len(seq) for seq in seqs])
                arr = torch.tensor([seq + [tok.eos_token_id] * (int(length.max())-len(seq))
                                    for seq in seqs])
                logits = model(input_ids=arr, use_cache=False).logits[torch.arange(len(keys)), length - 1]
                for j, k in enumerate(keys):
                    if i == 0:
                        distributions[k] = logits[j].double().log_softmax(-1)
                    if len(seqs[j]) == initial[j] or seqs[j][-1] != tok.eos_token_id:
                        seqs[j].append(int(logits[j].argmax()))
            for j, k in enumerate(keys):
                ids = seqs[j][initial[j]:]
                text = tok.decode(ids)
                entry = {"text": text, "ids": ids}
                if k in tgt:
                    lp = distributions[k]
                    top = lp.topk(2).indices.tolist()
                    rival = top[1] if top[0] == tgt[k] else top[0]
                    entry.update({"prefix": phrase_prefix(text, targets[k]),
                                  "first_token": ids[0] == tgt[k],
                                  "target_vs_best_other": float(lp[tgt[k]] - lp[rival]),
                                  "competitor": tok.decode([rival])})
                output[k] = entry
        return output, distributions

    def full(base_before):
        rows, lp = evaluate(tuple(probes), 6)
        before_rows, before_lp = base_before
        return {"rows": rows, "groups": {
            group: {"changed": sum(rows[k]["ids"] != before_rows[k]["ids"] for k in keys),
                    "first_token_changed": sum(rows[k]["ids"][0] != before_rows[k]["ids"][0] for k in keys),
                    "median_kl": statistics.median(float((before_lp[k].exp() * (before_lp[k]-lp[k])).sum())
                                                   for k in keys)}
            for group, keys in groups.items()}}

    row = {"algorithm": algorithm, "pair": pair["id"], "C": c_name, "probes": probes,
           "targets": targets, "paths": {}}
    for path in states:
        set_weights(states[path])
        before = evaluate(tuple(probes), 6)
        rec = {"before": before[0], "fixed": {}, "grid": []}
        row["paths"][path] = rec
        for source in states:
            apply(path, source)
            rec["fixed"][source] = full(before)
        for k in ("B", "C"):
            native = rec["fixed"][path]["rows"][k]
            assert native["text"] == pilot["branches"][path][k]["after_text"], (path, k, native)
        feasible = []
        for g in GAINS:
            for h in BOOSTS:
                apply(path, path, g, h)
                screen, _ = evaluate(("B", "C"), 1)
                point = {"C_gain": g, "B_boost": h, "screen": screen, "joint_prefix": False}
                rec["grid"].append(point)
                if all(screen[k]["first_token"] for k in ("B", "C")):
                    direct, _ = evaluate(("B", "C"), 6)
                    point["joint_prefix"] = all(direct[k]["prefix"] for k in ("B", "C"))
                    if point["joint_prefix"]:
                        feasible.append((abs(g - 1.) + h, h, g))
        for mode, candidates in (("scale_only", [p for p in feasible if p[1] == 0]),
                                 ("scale_and_boost", feasible)):
            if candidates:
                _, h, g = min(candidates)
                apply(path, path, g, h)
                rec[mode] = {"C_gain": g, "B_boost": h, **full(before)}
            else:
                rec[mode] = None
    with (out / "followup.jsonl").open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    print("FOLLOWUP", algorithm, pair["id"], c_name,
          {p: [(r[m]["C_gain"], r[m]["B_boost"]) if r[m] else None
               for m in ("scale_only", "scale_and_boost")] for p,r in row["paths"].items()}, flush=True)

if __name__ == "__main__":
    main(followup)
