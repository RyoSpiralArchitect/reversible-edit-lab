"""Audit and summarize the saved C crossover/gain sweep without model dependencies."""
import argparse
import hashlib
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import re
from statistics import median


ARCHIVE = Path(__file__).resolve().parents[1] / "results/20261217_selective_replay_edit_c"
# At cc1a7d6, most grid points have only the recorded joint flag after screening.
ARCHIVE_SHA256 = {
    "results.json": "a9a211fe5dab3fc6a818e3b64f25c1aea424a7e8e38760297bf0c155f3421424",
    "protocol.json": "826303bb6bc193e7f4230c89c7a8f6af0265f5a2d9fcf962e9d0d0a63befa8dd",
    "followup.jsonl": "db8847576e37a1c5c3ebfd5fdae98acc23c0c5d151213ef03907b7b893737ec5",
    "followup_protocol.json": "ee4a854d7bc31984927d78f24e49c75afd34537d739a2e188581a5dbb2925425",
    "refinement/followup.jsonl": "2c70cd05da1ded8fa17a6dccff8b76b924247b7b2244721ee7cd5e9fc6f5d985",
    "refinement/followup_protocol.json": "901cc796d6c6565cd904d816c808bf5b6af9ac261222003414480b0960904b9e",
}


def read_input(path, key, verify_archive=False):
    data = path.read_bytes()
    if verify_archive or path.resolve() == (ARCHIVE / key).resolve():
        if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256[key]:
            raise ValueError(f"archive checksum mismatch: {key}")
    return data


def succeeds(row, target):
    return re.match(re.escape(target) + r"(?=$|[\s.,!?;:\"')\]])", row["text"]) is not None


def audit(rows, protocol, original, original_protocol, *, refinement=False):
    if not __debug__:
        raise RuntimeError("audit requires enabled assertions")
    pairs = {"different_subjects", "conflicting_targets", "different_relations"}
    fixtures = {(r["algorithm"], r["pair"]["id"]): r for r in original["rows"]}
    assert len(original["rows"]) == len(fixtures) == 6
    assert set(fixtures) == set(product(("rome", "memit"), pairs))
    for fixture in fixtures.values():
        assert fixture["exact_undo_base_verified"] is True
        assert fixture["recomputed_matches_independent_B"] is True
        assert len(fixture["trials"]) == 2
        assert {t["C_request"] for t in fixture["trials"]} == set(original_protocol["C"])
    expected = ({("memit", "conflicting_targets", "same_relation")} if refinement else
                set(product(("rome", "memit"), pairs, ("same_relation", "different_relation"))))
    assert len(rows) == len(expected)
    assert {(r["algorithm"], r["pair"], r["C"]) for r in rows} == expected
    old = {(r["algorithm"], r["pair"]["id"], t["C_request"]): t["branches"]
           for r in original["rows"] for t in r["trials"]}
    counts, collateral, group_kl = Counter(), Counter(), defaultdict(list)
    fixed_diff = defaultdict(list)
    best = defaultdict(Counter)
    paired_changes = defaultdict(Counter)
    trials_by_c = Counter()
    details = []
    for row in rows:
        a, b, c = tag = (row["algorithm"], row["pair"], row["C"])
        assert set(row["paths"]) == {"stale", "fresh"}
        fixture = fixtures[a, b]["pair"]
        for k, req in (("A", fixture["A"]), ("B", fixture["B"]), ("C", original_protocol["C"][c][1])):
            assert row["probes"][k] == req["prompt"].format(req["subject"])
            assert row["targets"][k] == req["target_new"]["str"]
        for k in ("B", "C"):
            for i in range(3):
                assert row["targets"][f"{k}_para{i}"] == row["targets"][k]
        for group, prompts in (("geo", protocol["near"]["geography"]),
                               ("lang", protocol["near"]["language"]), ("far", protocol["far"])):
            for i, prompt in enumerate(prompts):
                assert row["probes"][f"{group}{i}"] == prompt
        for path, rec in row["paths"].items():
            assert set(rec["before"]) == set(row["probes"])
            for k, target in row["targets"].items():
                assert rec["before"][k]["prefix"] is succeeds(rec["before"][k], target)
            diagonal = rec["fixed"][path]["rows"]
            assert set(rec["fixed"]) == {"stale", "fresh"}
            for k in ("B","C"):
                assert diagonal[k]["text"] == old[tag][path][k]["after_text"]
                assert rec["before"][k]["text"] == old[tag][path][k]["before_text"]
            assert len(rec["grid"]) == len(protocol["gain_C"]) * len(protocol["additional_gain_B"])
            assert {(p["C_gain"], p["B_boost"]) for p in rec["grid"]} == set(product(
                protocol["gain_C"], protocol["additional_gain_B"]))
            for p in rec["grid"]:
                assert type(p["joint_prefix"]) is bool
                if p["joint_prefix"]:
                    assert all(p["screen"][k]["first_token"] for k in ("B", "C"))
                best[path][(p["C_gain"], p["B_boost"])] += int(p["joint_prefix"])
            all_points = [(abs(p["C_gain"]-1)+p["B_boost"], p["B_boost"], p["C_gain"])
                          for p in rec["grid"] if p["joint_prefix"]]
            for name, candidates in (("scale_only", [p for p in all_points if p[1] == 0]),
                                     ("scale_and_boost", all_points)):
                val = rec[name]
                if not candidates:
                    assert val is None
                    continue
                assert val is not None
                _, h, g = min(candidates)
                assert (val["C_gain"], val["B_boost"]) == (g, h)
                assert all(val["rows"][k]["prefix"] for k in ("B", "C"))
            for mode, value in (("native", rec["fixed"][path]),
                                ("cross", rec["fixed"]["fresh" if path == "stale" else "stale"]),
                                ("scale_only", rec["scale_only"]),
                                ("scale_and_boost", rec["scale_and_boost"])):
                if not value:
                    continue
                after = value["rows"]
                for k, target in row["targets"].items():
                    assert after[k]["prefix"] == succeeds(after[k], target)
                counts[path,mode,"C"] += after["C"]["prefix"]
                counts[path,mode,"B"] += after["B"]["prefix"]
                counts[path,mode,"B+C"] += after["C"]["prefix"] and after["B"]["prefix"]
                counts[path,mode,"A_before"] += rec["before"]["A"]["prefix"]
                counts[path,mode,"A_after"] += after["A"]["prefix"]
                for k in ("B", "C"):
                    counts[path,mode,k+"_para"] += sum(after[f"{k}_para{i}"]["prefix"] for i in range(3))
                for group, n in (("geo",6),("lang",6),("far",12)):
                    ids = [f"{group}{i}" for i in range(n)]
                    group_stats = value["groups"][group]
                    assert group_stats["changed"] == sum(after[k]["ids"] != rec["before"][k]["ids"] for k in ids)
                    assert group_stats["first_token_changed"] == sum(after[k]["ids"][0] != rec["before"][k]["ids"][0] for k in ids)
                    collateral[path,mode,group] += group_stats["changed"]
                    collateral[path,mode,group,"first"] += group_stats["first_token_changed"]
                    for known in ("B","C"):
                        target = row["targets"][known]
                        collateral[path,mode,group,known,"before"] += sum(
                            succeeds(rec["before"][k], target) for k in ids)
                        collateral[path,mode,group,known,"after"] += sum(
                            succeeds(after[k], target) for k in ids)
                        collateral[path,mode,group,known] += sum(
                            succeeds(after[k], target) and not succeeds(rec["before"][k], target)
                            for k in ids)
                    group_kl[path,mode,group].append(group_stats["median_kl"])
            v = rec["scale_and_boost"]
            b_win = diagonal["B"]["target_vs_best_other"]
            details.append((a,b,c,path,diagonal["B"]["competitor"],round(b_win,3),
                            None if not v else (v["C_gain"],v["B_boost"])))
        for mode in ("native", "scale_only", "scale_and_boost"):
            def branch(path):
                entry = row["paths"][path]
                return entry["fixed"][path] if mode == "native" else entry[mode]
            left, right = branch("stale"), branch("fresh")
            for path, entry in (("stale", left), ("fresh", right)):
                if entry is not None:
                    scores = entry["rows"]
                    trials_by_c[c,path,mode] += scores["B"]["prefix"] and scores["C"]["prefix"]
            if left and right:
                for group, n in (("geo",6),("lang",6),("far",12)):
                    for i in range(n):
                        k = f"{group}{i}"
                        masks = tuple(int(entry["rows"][k]["ids"] != row["paths"][path]["before"][k]["ids"])
                                      for path, entry in (("stale",left), ("fresh",right)))
                        paired_changes[mode,group][masks] += 1
        for source in ("stale", "fresh"):
            def change(path):
                entry = row["paths"][path]
                return (entry["fixed"][source]["rows"]["B"]["target_vs_best_other"]
                        - entry["before"]["B"]["target_vs_best_other"])
            fixed_diff[source].append(change("stale")-change("fresh"))
    print("B best competitor at native C and selected (C gain, B boost):")
    for d in details:
        print(*d, sep=" | ")
    for path in ("stale","fresh"):
        print(path)
        for mode in ("native","cross","scale_only","scale_and_boost"):
            print(mode, dict((k, counts[path,mode,k]) for k in ("B", "C", "B+C", "B_para", "C_para","A_before","A_after")),
                  "changed", {g:collateral[path,mode,g] for g in ("geo","lang","far")},
                  "first-token changed", {g:collateral[path,mode,g,"first"] for g in ("geo","lang","far")},
                  "new C word prefixes", {g:collateral[path,mode,g,"C"] for g in ("geo","lang","far")},
                  "new B word prefixes", {g:collateral[path,mode,g,"B"] for g in ("geo","lang","far")},
                  "B word prefix before/after", {g:tuple(collateral[path,mode,g,"B",phase] for phase in ("before","after"))
                                                  for g in ("geo","lang","far")},
                  "median of per-trial group-median KL",
                  {g:round(median(v),5) if (v := group_kl[path,mode,g]) else None for g in ("geo","lang","far")},
                  "available trials",len(group_kl[path,mode,"far"]))
        print("best fixed pair on these same cases", best[path].most_common(5))
    print("B+C by C relation:", sorted(trials_by_c.items()))
    print("Generation changes (reuse, recompute) on jointly available trials:")
    for key, v in paired_changes.items():
        print(key, dict(sorted(v.items())))
    for k, v in fixed_diff.items():
        print("fixed C source", k, "reuse > recompute:", sum(x>0 for x in v), "/",len(v),
              "min/median/max", round(min(v),3), round(median(v),3), round(max(v),3))
    assert set(original_protocol["C"]) == {"same_relation", "different_relation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("followup", type=Path)
    parser.add_argument("--pilot", type=Path, default=ARCHIVE)
    parser.add_argument("--refinement", type=Path)
    parser.add_argument("--verify-archive", action="store_true",
                        help="Require the archived input hashes even for copies in other directories")
    args = parser.parse_args()

    def read(directory, key):
        return read_input(directory / Path(key).name, key, args.verify_archive)

    def check_grid(directory, refinement=False):
        prefix = "refinement/" if refinement else ""
        rows = [json.loads(line) for line in read(directory, prefix + "followup.jsonl").splitlines()]
        protocol = json.loads(read(directory, prefix + "followup_protocol.json"))
        audit(rows, protocol, orig, orig_p, refinement=refinement)
        return rows

    orig, orig_p = (json.loads(read(args.pilot, name)) for name in ("results.json", "protocol.json"))
    primary = check_grid(args.followup)
    if args.refinement:
        print("\nPost hoc refinement of the MEMIT reuse miss only:")
        narrowed = check_grid(args.refinement, refinement=True)
        for row in narrowed:
            prior, = [r for r in primary if all(r[k] == row[k] for k in ("algorithm","pair","C"))]
            assert prior["paths"]["stale"]["scale_and_boost"] is None
            for path in ("stale", "fresh"):
                assert prior["paths"][path]["before"] == row["paths"][path]["before"]
                assert prior["paths"][path]["fixed"] == row["paths"][path]["fixed"]
        rescued = sum(r["paths"]["stale"]["scale_and_boost"] is not None for r in narrowed)
        print("Additional direct B+C passes for reuse after post hoc refinement:", rescued)


if __name__ == "__main__":
    main()
