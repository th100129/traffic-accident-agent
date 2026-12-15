'''Visual QA candidate generation and conservative export.

Unreviewed predictions must never become valid training answers.
Default execution performs a schema-only dry run.
'''

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "curated_balanced" / "curated_balanced"

sys.path.insert(0, str(ROOT / "scripts" / "visual_qa"))

CATEGORIES = {
    "collision_time": "At what time does the first visible collision occur?",
    "risk_factor": "What observable risk factors are present in the video?",
    "accident_summary": "Describe the observable events before, during, and after the main incident."
}

SPLITS = {"train": 659, "validation": 82, "test": 82}

BASELINES = {
    "collision_time": "EXP-07A",
    "risk_factor": "EXP-09A",
    "accident_summary": "EXP-10A"
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(data_dir):
    with (data_dir / "master_manifest.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = [
            row for row in csv.DictReader(f)
            if row["retained"] == "1"
        ]

    require(len(rows) == 823, "Retained count mismatch")
    require(
        Counter(r["final_split"] for r in rows) == SPLITS,
        "Split count mismatch"
    )

    seen = set()
    groups = {}

    for row in rows:
        vid = row["video_id"]
        group = row["group_id"]
        split = row["final_split"]

        require(vid and group, "Empty identifier")
        require(vid not in seen, "Duplicate video ID")
        require(
            row["source_file"] == vid + ".mp4",
            "Unexpected filename"
        )
        require(
            groups.setdefault(group, split) == split,
            "Group leakage"
        )
        seen.add(vid)

    return rows


def make_qa(video_id, category):
    require(category in CATEGORIES, "Unknown category")

    return {
        "qa_id": f"{video_id}_{category}_01",
        "category": category,
        "question": CATEGORIES[category],
        "answer": None,
        "source": ["video"],
        "is_valid": False
    }


def build_record(row, prefix):
    return {
        "video_id": row["video_id"],
        "group_id": row["group_id"],
        "video_path": str(
            PurePosixPath(prefix) / row["source_file"]
        ),
        "split": row["final_split"],
        "qa_pairs": [
            make_qa(row["video_id"], category)
            for category in CATEGORIES
        ]
    }


def validate_records(records):
    ids = set()

    for record in records:
        require(
            set(record) == {
                "video_id", "group_id", "video_path",
                "split", "qa_pairs"
            },
            "Record schema mismatch"
        )

        require(
            [q["category"] for q in record["qa_pairs"]]
            == list(CATEGORIES),
            "Category mismatch"
        )

        for qa in record["qa_pairs"]:
            require(
                set(qa) == {
                    "qa_id", "category", "question",
                    "answer", "source", "is_valid"
                },
                "QA schema mismatch"
            )

            expected = (
                f"{record['video_id']}_{qa['category']}_01"
            )

            require(qa["qa_id"] == expected, "QA ID mismatch")
            require(expected not in ids, "Duplicate QA ID")
            ids.add(expected)

            require(
                qa["answer"] is None
                and qa["is_valid"] is False,
                "Unreviewed answer must remain invalid"
            )

    return len(ids)


def infer_candidates(video_path, frame_count, fps, api, num_ctx):
    # Explicit candidate-only API.
    # Does not export predictions as verified answers.
    import experiment_collision_vlm as base
    import experiment_risk_factor_vlm as risk
    import experiment_accident_summary_vlm as summary

    require(video_path.is_file(), "Video missing")
    require(frame_count >= 5, "Insufficient frames")
    require(math.isfinite(fps) and fps > 0, "Invalid FPS")
    require(num_ctx in (4096, 8192), "Unsupported context")
    require(
        api in (
            "http://127.0.0.1:11434/api/generate",
            "http://127.0.0.1:11435/api/generate"
        ),
        "Only local inference is allowed"
    )

    indices = base.uniform_indices(frame_count)

    images = base.extract_frames(
        video_path, indices, fps, frame_count
    )

    require(len(images) == 5, "Frame count mismatch")

    times = [x["timestamp_sec"] for x in images]

    original = (
        base.API, base.OPTIONS,
        base.build_prompt, base.validate_response
    )

    candidates = {}

    adapters = {
        "collision_time": (
            original[2], original[3], 256
        ),
        "risk_factor": (
            risk.build_prompt, risk.validate_response, 512
        ),
        "accident_summary": (
            lambda imgs: summary.build_prompt(
                [x["timestamp_sec"] for x in imgs],
                experiment_id="EXP-10A"
            ),
            summary.validate_response, 512
        )
    }

    try:
        base.API = api

        for category, adapter in adapters.items():
            prompt, validator, predict = adapter

            base.build_prompt = prompt
            base.validate_response = validator
            base.OPTIONS = {
                **original[1],
                "num_ctx": num_ctx,
                "num_predict": predict
            }

            result = base.infer(images)

            candidates[category] = {
                "baseline": BASELINES[category],
                "options": dict(base.OPTIONS),
                "result": result,
                "semantic_review": "pending",
                "eligible_for_training": False,
                "eligible_for_final_evaluation": False
            }

            # No automatic retry or fallback.
            if result.get("api_error"):
                break

    finally:
        (
            base.API, base.OPTIONS,
            base.build_prompt, base.validate_response
        ) = original

    return {
        "video_sha256": file_sha(video_path),
        "frame_indices": indices,
        "timestamps": times,
        "model": base.MODEL,
        "candidates": candidates,
        "review_status": "pending"
    }


def save_dry_run(records, output):
    output.mkdir(parents=True, exist_ok=False)

    target = output / "visual_qa_dry_run.jsonl"

    with target.open("x", encoding="utf-8") as f:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=f)

    with target.open(encoding="utf-8") as f:
        restored = [json.loads(line) for line in f]

    require(restored == records, "JSONL round-trip failed")
    validate_records(restored)

    with (output / "visual_qa_dry_run_summary.csv").open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "split", "category", "total", "valid",
            "invalid", "valid_pct"
        ])

        for split in [*SPLITS, "all"]:
            selected = [
                r for r in records
                if split == "all" or r["split"] == split
            ]

            for category in [*CATEGORIES, "all"]:
                total = len(selected) * (
                    len(CATEGORIES) if category == "all" else 1
                )
                writer.writerow([
                    split, category, total, 0, total, "0.00"
                ])

    metadata = {
        "mode": "schema_only_dry_run",
        "videos": len(records),
        "qa_pairs": validate_records(records),
        "model_inference": False,
        "independent_review": False,
        "training_ready": False,
        "final_evaluation_ready": False,
        "production_batch_runner": "pending",
        "semantic_review_import": "pending",
        "source_schema_confirmation": "pending",
        "baselines": BASELINES
    }

    with (output / "dry_run_metadata.json").open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data-dir", type=Path, default=DATA
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True
    )
    parser.add_argument(
        "--video-prefix", default="videos"
    )
    parser.add_argument(
        "--dry-run", action="store_true", required=True
    )

    args = parser.parse_args()

    require(
        not args.output_dir.resolve().is_relative_to(ROOT),
        "Output must be outside repository"
    )

    rows = load_manifest(args.data_dir)

    records = [
        build_record(row, args.video_prefix)
        for row in rows
    ]

    require(
        validate_records(records) == 2469,
        "QA count mismatch"
    )

    metadata = save_dry_run(records, args.output_dir)
    print(json.dumps(metadata, indent=2))


def run_candidate_batch(
    rows, video_dir, output, api, num_ctx, limit
):
    """Generate review candidates, never training answers."""
    require(limit > 0, "Positive limit required")
    require(num_ctx in (4096, 8192), "Invalid context")

    require(
        all(r["final_split"] == "train" for r in rows),
        "Research inference must remain train-only"
    )

    output.mkdir(parents=True, exist_ok=True)

    completed = 0
    skipped = 0
    failed = 0

    for row in rows:
        vid = row["video_id"]

        require(
            Path(vid).name == vid,
            "Unsafe video ID"
        )

        target = output / f"{vid}.json"

        if target.exists():
            previous = json.loads(
                target.read_text(encoding="utf-8")
            )

            require(
                previous["video_id"] == vid
                and previous["group_id"] == row["group_id"]
                and previous["split"] == "train"
                and previous["api"] == api
                and previous["num_ctx"] == num_ctx,
                "Existing candidate configuration mismatch"
            )

            skipped += 1
            continue

        if completed + failed >= limit:
            break

        video = video_dir / row["source_file"]

        try:
            import cv2

            cap = cv2.VideoCapture(str(video))

            try:
                require(cap.isOpened(), "Video open failed")
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
            finally:
                cap.release()

            result = infer_candidates(
                video, count, fps, api, num_ctx
            )

            success = (
                len(result["candidates"]) == 3
                and all(
                    c["result"].get("status") == "PASS"
                    for c in result["candidates"].values()
                )
            )

            record = {
                "video_id": vid,
                "group_id": row["group_id"],
                "split": "train",
                "api": api,
                "num_ctx": num_ctx,
                "status": "PASS" if success else "FAIL",
                "candidate_result": result,
                "eligible_for_training": False,
                "eligible_for_final_evaluation": False,
                "independent_review": False
            }

        except Exception as exc:
            success = False

            record = {
                "video_id": vid,
                "group_id": row["group_id"],
                "split": "train",
                "api": api,
                "num_ctx": num_ctx,
                "status": "FAIL",
                "error": repr(exc),
                "eligible_for_training": False,
                "eligible_for_final_evaluation": False,
                "independent_review": False
            }

        temporary = target.with_suffix(".json.tmp")

        with temporary.open("x", encoding="utf-8") as f:
            json.dump(
                record, f,
                ensure_ascii=False,
                indent=2,
                allow_nan=False
            )

        temporary.rename(target)

        print(vid, record["status"], flush=True)

        if success:
            completed += 1
        else:
            failed += 1
            break

    return {
        "completed": completed,
        "skipped_existing": skipped,
        "failed": failed,
        "automatic_retry": False,
        "training_ready": False
    }


def candidate_batch_main():
    parser = argparse.ArgumentParser(
        description="Train-only Visual QA candidate generation"
    )

    parser.add_argument(
        "--candidate-batch",
        action="store_true",
        required=True
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA
    )
    parser.add_argument(
        "--video-dir", type=Path, required=True
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True
    )
    parser.add_argument(
        "--limit", type=int, required=True
    )
    parser.add_argument(
        "--num-ctx", type=int,
        choices=[4096, 8192], default=4096
    )

    args = parser.parse_args()

    require(
        not args.output_dir.resolve().is_relative_to(ROOT),
        "Output must be outside repository"
    )

    require(args.video_dir.is_dir(), "Video directory missing")

    rows = [
        row for row in load_manifest(args.data_dir)
        if row["final_split"] == "train"
    ]

    result = run_candidate_batch(
        rows,
        args.video_dir,
        args.output_dir,
        "http://127.0.0.1:11434/api/generate",
        args.num_ctx,
        args.limit
    )

    print(json.dumps(result, indent=2))

    if result["failed"]:
        raise SystemExit(1)




def apply_reviewed_answers(records, reviews, candidates):
    """Import independently reviewed answers.

    Reviews are human attestations, not automatic semantic validation.
    Candidate hashes bind reviews to the exact reviewed artifact.
    """
    import copy

    output = copy.deepcopy(records)

    index = {
        qa["qa_id"]: (record, qa)
        for record in output
        for qa in record["qa_pairs"]
    }

    seen = set()

    for review in reviews:
        qid = review["qa_id"]

        require(qid in index, "Unknown QA ID")
        require(qid not in seen, "Duplicate review")
        seen.add(qid)

        record, qa = index[qid]
        category = qa["category"]

        require(
            review["video_id"] == record["video_id"]
            and review["category"] == category
            and review["split"] == record["split"],
            "Review identity mismatch"
        )

        require(
            review["decision"] in ("accept", "reject"),
            "Unknown review decision"
        )

        if review["decision"] == "reject":
            continue

        require(
            record["split"] == "train",
            "Only train candidates currently supported"
        )

        require(
            review.get("independent_review") is True,
            "Independent review required"
        )

        reviewer = review.get("reviewer")
        generator = review.get("generator")

        require(
            isinstance(reviewer, str)
            and reviewer.strip()
            and isinstance(generator, str)
            and generator.strip()
            and reviewer.strip() != generator.strip(),
            "Independent reviewer identity required"
        )

        candidate = candidates.get(record["video_id"])

        require(candidate is not None, "Candidate missing")

        candidate_path = Path(candidate)

        require(
            file_sha(candidate_path)
            == review["candidate_sha256"],
            "Candidate hash mismatch"
        )

        artifact = json.loads(
            candidate_path.read_text(encoding="utf-8")
        )

        require(
            artifact["video_id"] == record["video_id"]
            and artifact["group_id"] == record["group_id"]
            and artifact["split"] == record["split"],
            "Candidate identity mismatch"
        )

        item = artifact["candidate_result"]["candidates"][category]

        require(
            item["result"]["status"] == "PASS"
            and not item["result"].get("api_error")
            and not item["result"].get("validation_error"),
            "Candidate generation failed"
        )

        parsed = item["result"].get("parsed_response")

        require(
            isinstance(parsed, dict),
            "Parsed candidate missing"
        )

        require(
            review.get("semantic_verified") is True
            and review.get("evidence_verified") is True,
            "Semantic and evidence verification required"
        )

        answer = review.get("answer")

        require(
            isinstance(answer, str) and answer.strip(),
            "Nonempty reviewed answer required"
        )

        if category == "collision_time":
            require(
                review.get("collision_confirmed") is True
                and review.get("timestamp_verified") is True,
                "Collision timestamp not verified"
            )

            seconds = float(review["collision_time_sec"])
            duration = float(review["video_duration_sec"])

            require(
                math.isfinite(seconds)
                and math.isfinite(duration)
                and 0 <= seconds < duration,
                "Invalid collision timestamp"
            )

            require(
                answer.strip() == f"{seconds:.3f} seconds",
                "Collision answer format mismatch"
            )

        elif category == "risk_factor":
            require(
                review.get("verified_factor_count", 0) >= 1
                and review.get("unverified_content_excluded") is True,
                "Verified risk factors required"
            )

        elif category == "accident_summary":
            require(
                review.get("verified_claim_count", 0) >= 1
                and review.get("event_relevance_verified") is True
                and review.get("temporal_phase_verified") is True
                and review.get("unverified_content_excluded") is True
                and review.get("collision_time_checked") is True,
                "Accident summary quality gate failed"
            )

        qa["answer"] = answer.strip()
        qa["is_valid"] = True

    return output


def validate_final_records(records):
    """Validate reviewed export without claiming semantic verification."""
    import copy

    skeleton = copy.deepcopy(records)

    for record in skeleton:
        for qa in record["qa_pairs"]:
            valid = qa["is_valid"]
            answer = qa["answer"]

            require(type(valid) is bool, "Invalid validity flag")

            require(
                (valid and isinstance(answer, str) and answer.strip())
                or (not valid and answer is None),
                "Answer validity mismatch"
            )

            qa["answer"] = None
            qa["is_valid"] = False

    return validate_records(skeleton)





def export_reviewed_dataset(
    data_dir, output, prefix, review_file, candidate_dir
):
    from generate_label_qa import (
        load_labels,
        load_manifest as load_team_manifest,
        validate_labels,
        check_splits
    )

    rows = load_manifest(data_dir)

    labels = load_labels(
        data_dir / "refined_labels.jsonl"
    )

    team_manifest = load_team_manifest(
        data_dir / "master_manifest.csv"
    )

    validate_labels(labels, team_manifest)
    check_splits(data_dir, labels)

    records = [
        build_record(row, prefix)
        for row in rows
    ]

    require(
        validate_records(records) == 2469,
        "Initial QA count mismatch"
    )

    reviews = []

    if review_file is not None:
        with review_file.open(encoding="utf-8-sig") as f:
            reviews = [
                json.loads(line)
                for line in f if line.strip()
            ]

    candidates = {}

    if candidate_dir is not None:
        require(
            candidate_dir.is_dir(),
            "Candidate directory missing"
        )

        for path in candidate_dir.glob("*.json"):
            candidates[path.stem] = path

    records = apply_reviewed_answers(
        records, reviews, candidates
    )

    require(
        validate_final_records(records) == 2469,
        "Final QA count mismatch"
    )

    valid_count = sum(
        q["is_valid"]
        for record in records
        for q in record["qa_pairs"]
    )

    require(
        valid_count == sum(
            r["decision"] == "accept"
            for r in reviews
        ),
        "Accepted review count mismatch"
    )

    # Empty exports must not be mistaken for training data.
    preview = valid_count == 0

    stem = (
        "visual_qa_preview"
        if preview else "visual_qa"
    )

    output.mkdir(parents=True, exist_ok=False)

    target = output / f"{stem}.jsonl"

    with target.open("x", encoding="utf-8") as f:
        for record in records:
            print(
                json.dumps(record, ensure_ascii=False),
                file=f
            )

    with target.open(encoding="utf-8") as f:
        restored = [json.loads(line) for line in f]

    require(restored == records, "Export round-trip failed")

    stats = []

    for split in [*SPLITS, "all"]:
        for category in [*CATEGORIES, "all"]:
            pairs = [
                q
                for r in records
                if split == "all" or r["split"] == split
                for q in r["qa_pairs"]
                if category == "all"
                or q["category"] == category
            ]

            total = len(pairs)
            valid = sum(q["is_valid"] for q in pairs)

            stats.append({
                "split": split,
                "category": category,
                "total": total,
                "valid": valid,
                "invalid": total - valid,
                "valid_pct": (
                    f"{100 * valid / total:.2f}"
                    if total else "0.00"
                )
            })

    summary_path = output / f"{stem}_summary.csv"

    with summary_path.open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(stats[0])
        )
        writer.writeheader()
        writer.writerows(stats)

    metadata = {
        "mode": (
            "unreviewed_preview"
            if preview else "reviewed_partial_export"
        ),
        "videos": len(records),
        "qa_pairs": 2469,
        "valid": valid_count,
        "invalid": 2469 - valid_count,
        "reviews_imported": len(reviews),
        "reviewed_answers_accepted": valid_count,
        "model_inference": False,
        "automatic_semantic_validation": False,
        "full_dataset_complete": False,
        "training_ready": False,
        "final_evaluation_ready": False,
        "team_schema_confirmation": "pending",
        "review_file_sha256": (
            file_sha(review_file)
            if review_file is not None else None
        ),
        "manifest_sha256": file_sha(
            data_dir / "master_manifest.csv"
        ),
        "labels_sha256": file_sha(
            data_dir / "refined_labels.jsonl"
        ),
        "output_sha256": {
            target.name: file_sha(target),
            summary_path.name: file_sha(summary_path)
        }
    }

    with (output / "export_metadata.json").open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2)

    return metadata


def export_main():
    parser = argparse.ArgumentParser(
        description="Export reviewed Visual QA records"
    )

    parser.add_argument(
        "--export", action="store_true", required=True
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True
    )
    parser.add_argument(
        "--video-prefix", default="videos"
    )
    parser.add_argument(
        "--review-file", type=Path
    )
    parser.add_argument(
        "--candidate-dir", type=Path
    )

    args = parser.parse_args()

    require(
        not args.output_dir.resolve().is_relative_to(ROOT),
        "Output must be outside repository"
    )

    require(
        (args.review_file is None)
        == (args.candidate_dir is None),
        "Provide both review file and candidate directory"
    )

    result = export_reviewed_dataset(
        args.data_dir,
        args.output_dir,
        args.video_prefix,
        args.review_file,
        args.candidate_dir
    )

    print(json.dumps(result, indent=2))



if __name__ == "__main__":
    if "--export" in sys.argv:
        export_main()
    elif "--candidate-batch" in sys.argv:
        candidate_batch_main()
    else:
        main()
