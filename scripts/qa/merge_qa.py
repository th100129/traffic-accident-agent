"""Build a local, review-pending merged QA dataset."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


SPLITS = ("train", "validation", "test")


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def norm(text):
    return " ".join(text.split()).casefold()


def merge(root, out):
    sources = {
        "label": [
            root / "label_qa" / "label_qa.jsonl"
        ],
        "fault_bbox": [
            root / "fault_bbox_qa" / f"{split}_qa.jsonl"
            for split in SPLITS
        ],
        "visual": [
            root / "visual_qa" / "visual_qa.jsonl"
        ],
    }

    records = {}
    group_splits = {}
    qa_ids = set()
    coverage = {}
    questions = defaultdict(list)

    for origin, paths in sources.items():
        seen_videos = set()

        for path in paths:
            for row in read_jsonl(path):
                vid = row["video_id"]
                split = row["split"]
                group = row["group_id"]

                meta = {
                    k: row[k]
                    for k in (
                        "video_id", "group_id",
                        "video_path", "split"
                    )
                }

                if split not in SPLITS or vid in seen_videos:
                    raise ValueError(
                        f"Invalid split or duplicate video: {vid}"
                    )

                if origin == "fault_bbox" and path.name != f"{split}_qa.jsonl":
                    raise ValueError(f"Source file split mismatch: {vid}")

                seen_videos.add(vid)

                if group_splits.setdefault(group, split) != split:
                    raise ValueError(f"Group split leak: {group}")

                record = records.setdefault(
                    vid, {**meta, "qa_pairs": []}
                )

                if any(record[k] != v for k, v in meta.items()):
                    raise ValueError(f"Metadata mismatch: {vid}")

                for original in row["qa_pairs"]:
                    q = dict(original)
                    qid = q["qa_id"]

                    if qid in qa_ids:
                        raise ValueError(f"Duplicate QA ID: {qid}")

                    qa_ids.add(qid)
                    valid = q["is_valid"]

                    if type(valid) is not bool:
                        raise ValueError(f"Invalid flag: {qid}")

                    if valid and (
                        not isinstance(q["answer"], str)
                        or not q["answer"].strip()
                    ):
                        raise ValueError(f"Empty valid answer: {qid}")

                    mode = q.get("input_type")

                    if mode is None and origin in {"label", "visual"}:
                        mode = "video"

                    if mode == "frame":
                        mode = "image"

                    if mode not in {"video", "image"}:
                        raise ValueError(f"Invalid modality: {qid}")

                    q["input_type"] = mode
                    q.setdefault("evidence", None)
                    q["dataset_origin"] = origin
                    q["merge_exclusion"] = []

                    if not valid:
                        q["merge_exclusion"].append("source_invalid")

                    if q.get("loader_eligible", True) is not True:
                        q["merge_exclusion"].append(
                            "source_loader_excluded"
                        )

                    if origin == "visual":
                        q["merge_exclusion"].append(
                            "visual_review_pending"
                        )

                    q["loader_eligible"] = not q["merge_exclusion"]

                    if valid:
                        evidence = q["evidence"] or {}

                        context = (
                            evidence.get("image_zip_path"),
                            evidence.get("image_file"),
                        ) if mode == "image" else ()

                        if mode == "image" and not all(context):
                            raise ValueError(
                                f"Missing image evidence: {qid}"
                            )

                        key = (
                            vid,
                            mode,
                            context,
                            norm(q["question"]),
                        )

                        questions[key].append(q)

                    record["qa_pairs"].append(q)

        coverage[origin] = seen_videos

    if any(ids != set(records) for ids in coverage.values()):
        raise ValueError("Source video coverage mismatch")

    duplicates = conflicts = 0

    for items in questions.values():
        if len(items) < 2:
            continue

        answers = {norm(q["answer"]) for q in items}

        if len(answers) > 1:
            conflicts += 1

            for q in items:
                q["merge_exclusion"].append("answer_conflict")
                q["loader_eligible"] = False

        else:
            eligible = [
                q for q in items if q["loader_eligible"]
            ]

            for q in eligible[1:]:
                duplicates += 1
                q["merge_exclusion"].append("duplicate_qa")
                q["loader_eligible"] = False

    out.mkdir(parents=True, exist_ok=False)

    summary = defaultdict(Counter)
    totals = {}

    for split in SPLITS:
        rows = [
            r for r in records.values()
            if r["split"] == split
        ]

        counts = Counter()

        with (out / f"{split}_qa.jsonl").open(
            "w", encoding="utf-8"
        ) as f:
            for row in rows:
                f.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )

                for q in row["qa_pairs"]:
                    for count in (
                        counts,
                        summary[split, q["category"]],
                    ):
                        count["total"] += 1
                        count["source_valid"] += int(q["is_valid"])
                        count["loader_eligible"] += int(
                            q["loader_eligible"]
                        )

        totals[split] = {
            "videos": len(rows),
            **counts,
        }

    with (out / "qa_dataset_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "split",
            "category",
            "total",
            "source_valid",
            "loader_eligible",
        ])

        for (split, category), counts in sorted(summary.items()):
            writer.writerow([
                split,
                category,
                counts["total"],
                counts["source_valid"],
                counts["loader_eligible"],
            ])

    report = {
        "status": "merged_candidate",
        "training_ready": False,
        "visual_review": "pending",
        "split_counts": totals,
        "unique_qa_ids": len(qa_ids),
        "group_leaks": 0,
        "metadata_mismatches": 0,
        "duplicate_qa_excluded": duplicates,
        "answer_conflict_groups": conflicts,
        "semantic_review": "pending",
    }

    (out / "qa_validation_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--qa-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    merge(args.qa_root, args.output_dir)