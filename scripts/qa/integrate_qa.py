"""Build local QA candidates only. Run from the checkout containing outputs/visual_qa_release."""
import argparse
import csv
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bbox_qa"))
from merge_fault_bbox_qa import BBOX, FAULT, SIZES, check_bbox, csv_rows, index, jsonl, require

LABEL = "accident_type accident_place road_environment pedestrian_action vehicle_action".split()
VISUAL = "collision_time risk_factor accident_summary".split()
SOURCES = {"label": dict.fromkeys(LABEL, 1), "fault_bbox": {**dict.fromkeys(FAULT, 1), **BBOX},
           "visual": dict.fromkeys(VISUAL, 1)}
CATS = [c for group in SOURCES.values() for c in group]
SPLITS = [*SIZES, "all"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def master(cur):
    rows = [r for r in csv_rows(cur / "master_manifest.csv") if r["retained"] == "1"]
    m = index(rows, "master")
    labels = index(jsonl(cur / "refined_labels.jsonl"), "labels")
    require(m.keys() == labels.keys(), "refined video IDs")
    groups = {}
    for split, size in SIZES.items():
        part = index(csv_rows(cur / f"{split}_manifest.csv"), split)
        require(len(part) == size and part.keys() == {v for v in m if m[v]["final_split"] == split},
                f"{split} ID mismatch")
        for v, row in part.items():
            g = m[v]["group_id"]
            require(g and g == row["group_id"] == labels[v]["group_id"] and
                    row["final_split"] == labels[v]["split"] == split and
                    m[v]["source_file"] == row["source_file"] == v + ".mp4", f"{v} join mismatch")
            require(groups.setdefault(g, split) == split, f"group leakage {g}")
    require(len(groups) == 667 and len(m) == sum(SIZES.values()), "master counts")
    return {v: dict(video_id=v, group_id=r["group_id"], split=r["final_split"],
                    video_path=f"videos/{v}.mp4", qa_pairs=[]) for v, r in sorted(m.items())}


def read_inputs(root, data):
    folder = data / "qa_integration"
    cur = data / "curated_balanced/curated_balanced"
    visual = root / "outputs/visual_qa_release"

    def one(name):
        matches = list(folder.rglob(name))
        require(len(matches) == 1, f"Expected one {name}, found {len(matches)}")
        return matches[0]

    paths = {"label": one("label_qa.jsonl"), "visual": visual / "visual_qa.jsonl"}
    paths.update({s: one(f"{s}_qa.jsonl") for s in SIZES})
    stats = [one("label_qa_summary.csv"), one("qa_summary.json"), visual / "visual_qa_summary.csv"]
    refs = [cur / n for n in ["master_manifest.csv", "refined_labels.jsonl",
                              *(s + "_manifest.csv" for s in SIZES)]]
    hashes = {p.name: sha(p) for p in [*paths.values(), *stats, *refs]}
    records = master(cur)
    seen = set()
    counts = Counter()
    valid = Counter()
    for tag, path in paths.items():
        owner = "fault_bbox" if tag in SIZES else tag
        incoming = index(jsonl(path), tag)
        require(incoming.keys() == {v for v, r in records.items() if tag not in SIZES or r["split"] == tag},
                f"{tag} coverage")
        for v, row in incoming.items():
            target = records[v]
            split = target["split"]
            require(all(row[k] == target[k] for k in ("video_id", "split", "group_id", "video_path")),
                    f"{tag} identity {v}")
            qs = row["qa_pairs"]
            require(isinstance(qs, list) and Counter(q["category"] for q in qs) == SOURCES[owner],
                    f"{tag} categories {v}")
            for q in qs:
                k, c, a, flag = q["qa_id"], q["category"], q["answer"], q["is_valid"]
                require(k not in seen and k in {f"{v}_{c}_{i:02d}" for i in range(1, SOURCES[owner][c]+1)},
                        f"duplicate or malformed ID {k}")
                seen.add(k)
                require(type(flag) is bool and isinstance(q["question"], str) and q["question"].strip()
                        and isinstance(q["source"], list) and q["source"]
                        and all(isinstance(x, str) and x.strip() for x in q["source"])
                        and (a is None or isinstance(a, str) and a.strip()), f"schema {k}")
                require(flag == (a is not None), f"validity/answer mismatch {k}")
                if c in BBOX:
                    check_bbox(q, v)
                    if flag:
                        require(q["evidence"]["frame_number"] >= 1, f"one-based frame {k}")
                elif c in FAULT:
                    require(q["input_type"] == "video" and "evidence" in q, f"fault metadata {k}")
                elif "input_type" in q:
                    require(q["input_type"] == "video", f"unexpected input type {k}")
                for s in (split, "all"):
                    for key in (c, owner):
                        counts[s, key] += 1
                        valid[s, key] += int(flag and a is not None)
                target["qa_pairs"].append(q)

    for owner, path, field in [("label", stats[0], "valid"), ("visual", stats[2], "rule_valid")]:
        table = {}
        for r in csv_rows(path):
            key = r["split"], r["category"]
            require(key not in table, f"duplicate summary {owner} {key}")
            table[key] = r
        for s in SIZES:
            for c in [*SOURCES[owner], "all"]:
                r = table[s, c]
                key = (s, owner if c == "all" else c)
                require((counts[key], valid[key]) == (int(r["total"]), int(r[field])), f"summary {key}")
    stats_b = json.loads(stats[1].read_text(encoding="utf-8-sig"))
    for s in SPLITS:
        row = stats_b[s]
        key = (s, "fault_bbox")
        require((row["videos"], row["qa_total"], row["qa_valid"], row["qa_invalid"]) ==
                (SIZES.get(s, len(records)), counts[key], valid[key], counts[key]-valid[key]), f"summary {s}")
        if s != "all":
            for c in SOURCES["fault_bbox"]:
                sub = row["categories"][c]
                require((sub["valid"], sub["invalid"]) == (valid[s,c], counts[s,c]-valid[s,c]), c)
    return records, counts, valid, hashes


def analyze(records, selected):
    excluded, issues = [], []
    answers = defaultdict(Counter)
    pool = defaultdict(list)
    repeated = defaultdict(list)
    for v, r in records.items():
        split = r["split"]
        kept = []
        by_question = defaultdict(list)
        for q in r["qa_pairs"]:
            c, a = q["category"], q["answer"]
            reason = []
            if not q["is_valid"]:
                reason.append("invalid")
            if a is None:
                reason.append("null_answer")
            if c not in selected:
                reason.append("category_filter")
            if reason:
                excluded.append(dict(video_id=v, split=split, qa_id=q["qa_id"], category=c,
                                     reasons=reason, original_reason=q.get("exclusion_reason")))
                continue
            kept.append(q)
            for s in (split, "all"):
                answers[s,c][a] += 1
            pool[split,c].append((r,q))
            question = norm(q["question"])
            by_question[question].append(q)
            repeated[question, norm(a)].append((split, q["qa_id"]))
        for qs in by_question.values():
            if len(qs) > 1:
                kind = "conflict_candidate" if len({norm(q["answer"]) for q in qs}) > 1 else "duplicate"
                issues.append(dict(kind=kind, video_id=v, qa_ids=[q["qa_id"] for q in qs]))
        r["qa_pairs"] = kept
    for refs in repeated.values():
        if len({s for s,k in refs}) > 1:
            issues.append(dict(kind="cross_split_text", qa_ids=[k for s,k in refs]))
    return excluded, issues, answers, pool


def statistics(counts, valid, answers, pool):
    summary, distribution, review = [], [], []
    for s in SPLITS:
        for c in CATS:
            freq = answers[s,c]
            n = freq.total()
            top = freq.most_common(1)[0][1] if n else 0
            summary.append(dict(split=s, category=c, total=counts[s,c], input_valid=valid[s,c],
                                candidates=n, excluded=counts[s,c]-n, unique_answers=len(freq),
                                top_count=top, top_pct=round(100*top/n,2) if n else None,
                                single_answer=bool(n and len(freq)==1)))
            for a, count in freq.most_common():
                distribution.append(dict(split=s,category=c,answer=a,count=count,pct=round(100*count/n,4)))
            if s == "all" or not n:
                continue
            # One common and one rare answer per nonempty stratum, deterministic tie breaks.
            seen = set()
            for reason, sign in [("common",-1), ("rare",1)]:
                candidates = [(r,q) for r,q in pool[s,c] if q["answer"] not in seen]
                if not candidates:
                    continue
                r,q = min(candidates,key=lambda x:(sign*freq[x[1]["answer"]],x[1]["qa_id"]))
                seen.add(q["answer"])
                review.append(dict(**{k:r[k] for k in r if k!="qa_pairs"}, **q,
                                   selection=reason, review_status="pending", notes=""))
    return summary, distribution, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.cwd().parent / "data")
    parser.add_argument("--categories", nargs="+", choices=CATS, default=CATS)
    parser.add_argument("--out", type=Path, default=Path("outputs/qa_integration"))
    args = parser.parse_args()
    out = args.out.resolve()
    require((Path.cwd()/"outputs").resolve() in out.parents and not out.exists(), "Use a new outputs directory")
    records, counts, valid, hashes = read_inputs(Path.cwd(), args.data)
    excluded, issues, answers, pool = analyze(records, set(args.categories))
    summary, distribution, review = statistics(counts, valid, answers, pool)
    totals = {s:sum(len(pool[s,c]) for c in CATS) for s in SIZES}
    sources = {k:valid["all",k] for k in SOURCES}
    require(sum(totals.values())+len(excluded)==sum(counts["all",c] for c in CATS), "slot accounting")
    require(sources == {"label":4032,"fault_bbox":4128,"visual":447}, "unexpected source release")
    out.mkdir(parents=True, exist_ok=False)

    def write(name, items):
        path = out/name
        with path.open("x", encoding="utf8", newline="\n") as stream:
            for item in items:
                stream.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+"\n")
        require(list(jsonl(path)) == items, f"round trip {name}")

    for s in SIZES:
        part = [r for r in records.values() if r["split"] == s]
        require(len(part)==SIZES[s] and all(q["is_valid"] and q["answer"] for r in part for q in r["qa_pairs"]),s)
        write(s+"_qa.jsonl",part)
    write("excluded.jsonl",excluded)
    write("review_samples.jsonl",review)
    write("text_checks.jsonl",issues)
    write("answer_distribution.jsonl",distribution)
    with (out/"qa_dataset_summary.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    report = dict(status="candidate", training_ready=False, team_review="pending",
                  visual_rule_valid_only=447, human_reviews_completed=0,
                  selected_categories=sorted(set(args.categories)), videos=SIZES, groups=667,
                  input_valid=sources, candidate_counts=totals, candidates=sum(totals.values()),
                  empty_videos=sum(not r["qa_pairs"] for r in records.values()),
                  excluded=len(excluded), exclusions=Counter("+".join(x["reasons"]) for x in excluded),
                  checks=dict(source_statistics_match=True, qa_id_duplicates=0, group_leaks=0,
                              identity_mismatches=0, round_trip=True),
                  text_checks=Counter(x["kind"] for x in issues),
                  repeat_policy="NFC and whitespace. Identical text is not proof of leakage. Review separately.",
                  sample_count=len(review), sample_policy="common and rare distinct answers per split/category",
                  input_sha256=hashes, output_sha256={p.name:sha(p) for p in out.iterdir()})
    with (out/"qa_validation_report.json").open("x",encoding="utf8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    print(totals, report["candidates"], len(excluded), report["text_checks"], len(review))


if __name__ == "__main__":
    main()
