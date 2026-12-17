"""Read the PR #12 archive and independent device observations without torch."""
from dataclasses import dataclass
from decimal import Decimal
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

from audit_edit_c_followup import read_input, succeeds

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/20261217_selective_replay_edit_c"
POLICY = ROOT / "results/20261217_edit_c_pareto/policy.json"
PATHS = ("stale", "fresh")
PANELS = {"geo": 6, "lang": 6, "far": 12}
TARGETS = {"A", "B", "C"} | {f"{k}_para{i}" for k in "BC" for i in range(3)}
PROBES = TARGETS | {f"{group}{i}" for group, n in PANELS.items() for i in range(n)}
MAXIMIZE = ("B_direct", "C_direct", "B_para", "C_para")
MINIMIZE = ("A_return", "geo_changed", "lang_changed", "far_changed", "geo_kl", "lang_kl", "far_kl")
AXES = MAXIMIZE + MINIMIZE


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def gain(row):
    gh = row["C_gain"], row["B_boost"]
    check(all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in gh), "invalid dose")
    return gh


def cost(gh):
    """Compare the declared decimal doses exactly before breaking ties."""
    g, h = (Decimal(str(value)) for value in gh)
    return abs(1 - g) + h, h, g


def historical_cost(gh):
    """Replay the original runner and preserve the archived listing order."""
    g, h = gh
    return abs(1 - g) + h, h, g


def valid_kl(value):
    check(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid KL")
    return value


@dataclass
class Point:
    joint: bool
    scores: dict
    a_before: bool
    a_after: bool | None = None
    changes: dict | None = None
    screen: tuple | None = None

    @property
    def complete(self):
        return all(self.scores[k] is not None for k in AXES)


def prefixes(texts, targets):
    check(set(texts) == set(targets) == TARGETS, "missing or extra target probes")
    return {k: succeeds({"text": texts[k]}, target) for k, target in targets.items()}


def validate_ids(ids):
    check(set(ids) == PROBES, "unexpected generation panel")
    eos = 50256  # Pinned GPT-2 vocabulary
    for seq in ids.values():
        check(isinstance(seq, list) and 1 <= len(seq) <= 6
              and all(type(t) is int and 0 <= t <= eos for t in seq)
              and eos not in seq[:-1] and (len(seq) == 6 or seq[-1] == eos),
              "invalid continuation (expected six tokens or terminal EOS)")


def score(targets, before, after, medians):
    """Compare token sequences to the receiving path's own pre-C state."""
    validate_ids(before["ids"])
    validate_ids(after["ids"])
    old = prefixes(before["text"], targets)["A"]
    hit = prefixes(after["text"], targets)
    axes = {"A_return": int(hit["A"] and not old)}
    for k in "BC":
        axes[k + "_direct"] = int(hit[k])
        axes[k + "_para"] = sum(hit[f"{k}_para{i}"] for i in range(3))
    changes = {}
    for group, n in PANELS.items():
        keys = [f"{group}{i}" for i in range(n)]
        changes[group] = tuple(before["ids"][k] != after["ids"][k] for k in keys)
        axes[group + "_changed"] = sum(changes[group])
        value = medians.get(group)
        axes[group + "_kl"] = None if value is None else valid_kl(value)
    return Point(hit["B"] and hit["C"], axes, old, hit["A"], changes)


def saved_output(rows, targets):
    for key, target in targets.items():
        check(rows[key]["prefix"] == succeeds(rows[key], target), "prefix mismatch")
    return {"ids": {k: v["ids"] for k, v in rows.items()},
            "text": {k: rows[k]["text"] for k in targets}}


def saved_points(rec, path, targets, expected):
    """Deduplicate by native dose. The off-diagonal C source is a different intervention."""
    before = saved_output(rec["before"], targets)
    validate_ids(before["ids"])
    grid = {gain(p): p for p in rec["grid"]}
    check(len(grid) == len(rec["grid"]) and set(grid) == expected, "duplicate or missing grid point")
    full = {}
    if (1, 0) in grid:
        full[1, 0] = rec["fixed"][path]
    for mode in ("scale_only", "scale_and_boost"):
        chosen = rec[mode]
        eligible = [gh for gh, p in grid.items() if p["joint_prefix"]
                    and (mode == "scale_and_boost" or gh[1] == 0)]
        check((gain(chosen) if chosen else None) == min(eligible, key=historical_cost, default=None),
              "archived selection mismatch")
        if chosen:
            gh = gain(chosen)
            if gh in full:
                check(all(full[gh][k] == chosen[k] for k in ("rows", "groups")),
                      "conflicting repeated measurement")
            full[gh] = chosen
    points = {}
    for gh, item in grid.items():
        joint = item["joint_prefix"]
        screen = tuple(item["screen"][k]["first_token"] for k in "BC")
        check(all(type(x) is bool for x in (*screen, joint)) and (not joint or all(screen)),
              "inconsistent direct screen")
        if gh in full:
            details = full[gh]
            medians = {g: v.get("median_kl") for g, v in details["groups"].items()}
            p = score(targets, before, saved_output(details["rows"], targets), medians)
            check(p.joint == joint, "screen and full joint disagree")
            for group in PANELS:
                check(p.scores[group + "_changed"] == details["groups"][group]["changed"],
                      "stored change count disagrees with IDs")
        else:
            # A positive conjunction records both passes. A negative does not identify
            # the two six-token outcomes. The one-token prefix is never substituted.
            axes = dict.fromkeys(AXES)
            if joint:
                axes["B_direct"] = axes["C_direct"] = 1
            p = Point(joint, axes, rec["before"]["A"]["prefix"])
        p.screen = screen
        points[gh] = p
    return points


def load_archive(root):
    cells, targets = {}, {}
    expected = set(product(("rome", "memit"),
                           ("different_subjects", "conflicting_targets", "different_relations"),
                           ("same_relation", "different_relation")))

    def read(path):
        return read_input(path, path.relative_to(root).as_posix())

    for label, folder in (("primary", root), ("refinement", root / "refinement")):
        rules = json.loads(read(folder / "followup_protocol.json"))
        gains = set(product(rules["gain_C"], rules["additional_gain_B"]))
        rows = [json.loads(line) for line in read(folder / "followup.jsonl").splitlines()]
        required = expected if label == "primary" else {("memit", "conflicting_targets", "same_relation")}
        check(len(rows) == len(required), "unexpected case count")
        for r in rows:
            tag = r["algorithm"], r["pair"], r["C"]
            key = (label, *tag)
            check(tag in required and key not in cells, "duplicate or unknown cell")
            check(set(r["paths"]) == set(PATHS) and set(r["probes"]) == PROBES, "unmatched panel")
            targets[key] = r["targets"]
            cells[key] = {p: saved_points(r["paths"][p], p, r["targets"], gains) for p in PATHS}
    return cells, targets


def device_points(record, targets, expected):
    points = {}
    for item in record["points"]:
        gh = gain(item)
        check(gh not in points and gh in expected, "duplicate or unknown device dose")
        check(set(item["kl"]) == PROBES, "incomplete device KL")
        kl = {k: valid_kl(v) for k, v in item["kl"].items()}
        medians = {g: median(kl[f"{g}{i}"] for i in range(n)) for g, n in PANELS.items()}
        points[gh] = score(targets, record["before"], item, medians)
    check(points.keys() == expected.keys(), "missing device dose")
    return points


def load_device(directory, root, archive, targets):
    manifest = json.loads((directory / "device.json").read_text())
    for name in ("mps.jsonl", "run.json", "results.json"):
        path = directory / name
        if name == "results.json" and not path.exists():
            path = root / name  # The byte-identical CPU pilot output need only be stored once.
        check(digest(path) == manifest["output_sha256"][name], f"device checksum mismatch for {name}")
    for name in ("results.json", "followup.jsonl", "refinement/followup.jsonl",
                 "followup_protocol.json", "refinement/followup_protocol.json"):
        key = str(ARCHIVE.relative_to(ROOT) / name)
        check(digest(root / name) == manifest["source_sha256"][key], f"archive mismatch for {name}")
    check(digest(root / "results.json") == manifest["output_sha256"]["results.json"],
          "rerun CPU pilot differs from original")
    cells = {key: {} for key in archive}
    for record in read_lines(directory / "mps.jsonl"):
        key = tuple(record[k] for k in ("grid", "algorithm", "pair", "C"))
        path = record["path"]
        check(key in cells and path in PATHS and path not in cells[key], "unexpected device arm")
        cells[key][path] = device_points(record, targets[key], archive[key][path])
    check(all(set(v) == set(PATHS) for v in cells.values()), "unpaired device data")
    return cells
