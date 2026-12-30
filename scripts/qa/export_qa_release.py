"""Preview or publish a reviewed copy of merged_candidate (Python 3.10+, stdlib)."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

SPLITS = ("train", "validation", "test")
DIAGNOSTIC = {"spatial_relation", "accident_participant"}
VISUAL = {"risk_factor", "accident_summary"}
INPUTS = [f"{s}_qa.jsonl" for s in SPLITS] + ["qa_dataset_summary.csv", "qa_validation_report.json"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ids(values, allowed):
    check(isinstance(values, list) and len(values) == len(set(values)), "Expected unique ID list")
    check(set(values) <= allowed, "Unknown or ineligible ID")
    return set(values)


def plan(source, inputs, policy):
    check(policy["profile"] in ("general11", "core9"), "Choose a profile")
    files = {name: source / name for name in INPUTS}
    files.update({n: inputs / n for n in ("scope41.csv", "visual447.csv")})
    check(policy["input_sha256"] == {n: sha(p) for n, p in files.items()}, "Input version mismatch")
    report = load(source / "qa_validation_report.json")
    check(report["status"] == "merged_candidate", "Expected merged_candidate")
    scoped = table(files["scope41.csv"])
    scope = {x["qa_id"]: x["scope"] for x in scoped}
    check(Counter(scope.values()) == {"direct": 16, "derived": 25} and len(scoped) == 41, "Scope")
    visual = table(files["visual447.csv"])
    vis = {x["qa_id"]: x for x in visual}
    check(len(vis) == len(visual) == 447, "Visual review list")
    mode = policy["holdback"]
    check(mode in ("none", "direct", "all", "custom"), "Choose holdback")
    custom = ids(policy["custom_holdback_ids"], set(scope))
    check(mode == "custom" or not custom, "Unused custom holdback")
    blocked = custom if mode == "custom" else {
        k for k, kind in scope.items() if mode == "all" or mode == kind
    }
    approved = ids(policy["visual_approved_ids"], set(vis))
    check(not approved & blocked, "Visual approval conflicts with holdback")
    if approved:
        check(policy["visual_interface_ready"] is True, "Confirm B/C Visual support")
        check(isinstance(policy["visual_basis"], str) and policy["visual_basis"].strip(), "Visual basis")
    check(not (approved & scope.keys()), "Resolve scoped Visual cases in a new reviewed version first")
    excluded = DIAGNOSTIC if policy["profile"] == "core9" else set()
    records, all_ids, groups, videos = {}, set(), {}, set()
    stats, split_counts, selected = [], {}, set()
    for split in SPLITS:
        path = source / f"{split}_qa.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
        records[split] = rows
        counts = {}
        for row in rows:
            v, group = row["video_id"], row["group_id"]
            check(v not in videos and row["split"] == split and groups.setdefault(group, split) == split, v)
            videos.add(v)
            for q in row["qa_pairs"]:
                k, cat = q["qa_id"], q["category"]
                check(k not in all_ids and k.startswith(v + "_"), k)
                all_ids.add(k)
                valid = q["is_valid"]
                check(type(valid) is bool and type(q["loader_eligible"]) is bool, k)
                check((k in vis) == (valid and cat in VISUAL), k)
                reasons = q["merge_exclusion"]
                if k in vis:
                    check(all(vis[k][f] == value for f, value in
                              (("split", split), ("video_id", v), ("category", cat))), k)
                    check(not q["loader_eligible"] and reasons == ["visual_review_pending"], k)
                    if k in approved:
                        reasons.remove("visual_review_pending")
                if q["loader_eligible"] and cat in excluded:
                    reasons.append("profile_excluded")
                if k in blocked:
                    reasons.append("team_holdback")
                enabled = valid and (q["loader_eligible"] or k in approved) and not reasons
                q["loader_eligible"] = enabled
                if enabled:
                    selected.add(k)
                count = counts.setdefault(cat, Counter())
                count.update(total=1, source_valid=int(valid), loader_eligible=int(enabled))
        stats.extend(dict(split=split, category=cat, **counts[cat]) for cat in sorted(counts))
        split_counts[split] = dict(videos=len(rows), **{
            field: sum(c[field] for c in counts.values())
            for field in ("total", "source_valid", "loader_eligible")
        })
        for field in ("videos", "total", "source_valid"):
            check(split_counts[split][field] == report["split_counts"][split][field], field)
    check(len(all_ids) == 12345 and len(videos) == 823 and len(groups) == 667, "Release size")
    check(scope.keys() <= all_ids and vis.keys() <= all_ids and approved <= selected, "Unknown IDs")
    check(not blocked & selected, "Holdback leak")
    original = table(files["qa_dataset_summary.csv"])
    check(len(original) == len(stats) and set(original[0]) == set(stats[0]), "Summary columns")
    fields = ("split", "category", "total", "source_valid")
    check(sorted(tuple(str(r[k]) for k in fields) for r in stats) ==
          sorted(tuple(r[k] for k in fields) for r in original), "Source totals")
    stats.sort(key=lambda row: (row["split"], row["category"]))
    report.update(status="filtered_release", training_ready=policy["training_ready"],
                  split_counts=split_counts, visual_review="partial" if approved else "pending",
                  semantic_review="scoped", selection_policy=policy,
                  visual_enabled=len(approved), eligible_total=len(selected),
                  eligible_id_sha256=hashlib.sha256("\n".join(sorted(selected)).encode()).hexdigest())
    return records, stats, report


def write_release(dest, result):
    records, stats, report = result
    dest.mkdir(parents=True, exist_ok=False)
    for split, rows in records.items():
        path = dest / f"{split}_qa.jsonl"
        with path.open("x", encoding="utf8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        check([json.loads(line) for line in path.read_text(encoding="utf8").splitlines()] == rows, split)
    path = dest / "qa_dataset_summary.csv"
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    check(table(path) == [{k: str(v) for k, v in r.items()} for r in stats], "Summary round trip")
    report["output_sha256"] = {p.name: sha(p) for p in dest.iterdir()}
    with (dest / "qa_validation_report.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    check(load(dest / "qa_validation_report.json") == report, "Report round trip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inputs", "policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, help="Only write after team approval, to a new directory")
    output.add_argument("--proposal-out", type=Path, help="Write a non-training proposal only")
    args = parser.parse_args()
    policy = load(args.policy)
    check(type(policy["training_ready"]) is bool, "training_ready must be bool")
    result = plan(args.source, args.inputs, policy)
    report = result[2]
    print(report["split_counts"], report["eligible_total"], report["eligible_id_sha256"])
    target = args.out or args.proposal_out
    if target is None:
        print("Preview only")
        return
    if args.proposal_out is not None:
        check(policy["team_approved"] is False and policy["decision_ref"] == ""
              and policy["training_ready"] is False and not policy["visual_approved_ids"],
              "Proposals must remain unapproved, with Visual pending and training disabled")
        report.update(status="team_a_proposal", team_approved=False, training_ready=False)
    else:
        check(policy["team_approved"] is True and isinstance(policy["decision_ref"], str)
              and policy["decision_ref"].strip(), "Team approval and decision reference required")
    check(policy["confirmed_id_sha256"] == report["eligible_id_sha256"], "Confirm the preview ID digest")
    dest = target.resolve()
    check(not dest.exists() and not target.is_symlink(), "Use a new directory")
    for source in (args.source, args.inputs):
        check(not dest.is_relative_to(source.resolve()), "Output must be separate from input")
    write_release(dest, result)
    print("Created", dest)


if __name__ == "__main__":
    main()
