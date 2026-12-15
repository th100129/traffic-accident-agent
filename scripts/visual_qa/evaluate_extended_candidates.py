"""Evaluate frozen candidate methods on extended Train samples."""

import csv
import json
import math
import hashlib
from pathlib import Path
from datetime import datetime
from statistics import mean
from collections import Counter

import search_collision_candidates as baseline
import search_candidates_stabilized as improved


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "visual_qa_extended"
REVIEWS = DATA / "human_review"

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
OUTPUT = DATA / "evaluation" / STAMP

FIELDS = (
    "risk_factor",
    "before",
    "during",
    "after",
    "uncertainty"
)

EPS = 1e-8


def save_json(path, value):
    path.write_text(
        json.dumps(
            value, ensure_ascii=False, indent=2
        ),
        encoding="utf-8"
    )


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_references():
    with (DATA / "extended_manifest.csv").open(
        encoding="utf-8-sig"
    ) as f:
        manifest = list(csv.DictReader(f))

    require(len(manifest) == 20, "Manifest count mismatch")

    require(
        len({r["sample_id"] for r in manifest}) == 20,
        "Duplicate sample IDs"
    )

    require(
        len({r["group_id"] for r in manifest}) == 20,
        "Duplicate groups"
    )

    references = []

    for meta in manifest:
        sid = meta["sample_id"]

        paths = sorted(
            REVIEWS.glob(sid + "_*.json"),
            reverse=True
        )

        require(bool(paths), f"Missing review: {sid}")

        path = paths[0]
        raw = path.read_bytes()
        ref = json.loads(raw.decode("utf-8-sig"))

        require(
            ref["schema_version"] == "2.0",
            f"Schema mismatch: {sid}"
        )

        for key in (
            "sample_id", "video_id", "group_id",
            "category", "viewpoint"
        ):
            require(
                ref[key] == meta[key],
                f"Metadata mismatch: {sid} {key}"
            )

        require(
            ref["split"] == meta["split"] == "train",
            f"Split mismatch: {sid}"
        )

        require(
            ref["prior_model_exposure"] is False,
            f"Prior exposure: {sid}"
        )

        require(
            ref["eligible_for_training"] is False
            and ref["eligible_for_final_evaluation"] is False,
            f"Unexpected approval: {sid}"
        )

        fps = float(ref["fps"])
        total = int(ref["frame_count"])

        require(
            math.isfinite(fps) and fps > 0 and total > 0,
            f"Invalid metadata: {sid}"
        )

        require(
            math.isclose(fps, float(meta["fps"]))
            and total == int(meta["decoded_frames"]),
            f"Frame metadata mismatch: {sid}"
        )

        require(
            ref["frame_index_base"] == 0,
            f"Frame index base mismatch: {sid}"
        )

        verdict = ref["verdict"]

        require(
            verdict in {
                "direct", "indirect",
                "undetermined", "not_observed"
            },
            f"Invalid verdict: {sid}"
        )

        s = ref["collision_candidate_start_frame"]
        m = ref["estimated_collision_frame"]
        e = ref["collision_candidate_end_frame"]

        for frame, key in [
            (s, "collision_candidate_start_sec"),
            (m, "estimated_collision_sec"),
            (e, "collision_candidate_end_sec")
        ]:
            value = ref[key]

            if frame is None:
                require(value is None, f"Null mismatch: {sid}")
            else:
                require(
                    type(frame) is int and 0 <= frame < total,
                    f"Invalid frame: {sid}"
                )

                require(
                    value is not None
                    and math.isclose(frame / fps, value),
                    f"Timestamp mismatch: {sid}"
                )

        if verdict in {"direct", "indirect"}:
            require(
                s is not None and e is not None and s <= e,
                f"Invalid interval: {sid}"
            )

            require(
                m is None or s <= m <= e,
                f"Invalid estimate: {sid}"
            )
        else:
            require(
                s is None and m is None and e is None,
                f"Unexpected timestamps: {sid}"
            )

        require(
            bool(ref["evidence"].strip()),
            f"Missing collision evidence: {sid}"
        )

        qa = ref["visual_qa_reference"]

        for key in FIELDS:
            require(key in qa, f"Missing QA key: {sid} {key}")

            require(
                qa[key] is None or isinstance(qa[key], str),
                f"Invalid QA field: {sid} {key}"
            )

        ref["reference_filename"] = path.name
        ref["reference_sha256"] = hashlib.sha256(raw).hexdigest()
        ref["filename"] = meta["filename"]

        ref["interval_width_sec"] = (
            None if s is None else (e - s) / fps
        )

        ref["boundary_case"] = (
            e is not None and e >= total - 3
        )

        references.append(ref)

    return references


def contains(candidate, t):
    return (
        candidate["start_sec"] - EPS
        <= t
        <= candidate["end_sec"] + EPS
    )


def overlaps(candidate, s, e):
    return (
        candidate["start_sec"] <= e + EPS
        and candidate["end_sec"] >= s - EPS
    )


def distance(candidate, t):
    return max(
        candidate["start_sec"] - t,
        t - candidate["end_sec"],
        0.0
    )


def union_duration(candidates):
    intervals = sorted(
        (c["start_sec"], c["end_sec"])
        for c in candidates
    )

    merged = []

    for a, b in intervals:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    return sum(b - a for a, b in merged)


def evaluate(result, ref, method):
    candidates = sorted(
        result["candidates"],
        key=lambda c: c["rank"]
    )[:3]

    first = candidates[0] if candidates else None

    s = ref["collision_candidate_start_sec"]
    t = ref["estimated_collision_sec"]
    e = ref["collision_candidate_end_sec"]

    interval_valid = s is not None and e is not None
    point_valid = t is not None

    return {
        "method": method,
        "sample_id": ref["sample_id"],
        "viewpoint": ref["viewpoint"],
        "category": ref["category"],
        "verdict": ref["verdict"],
        "reference_start_sec": s,
        "reference_estimate_sec": t,
        "reference_end_sec": e,
        "reference_width_sec": ref["interval_width_sec"],
        "boundary_case": ref["boundary_case"],
        "candidate_count": len(candidates),
        "top1_center_sec": (
            first["center_sec"] if first else None
        ),
        "top1_hit": (
            int(bool(first) and contains(first, t))
            if point_valid else None
        ),
        "top3_hit": (
            int(any(contains(c, t) for c in candidates))
            if point_valid else None
        ),
        "top1_overlap": (
            int(bool(first) and overlaps(first, s, e))
            if interval_valid else None
        ),
        "top3_overlap": (
            int(any(overlaps(c, s, e) for c in candidates))
            if interval_valid else None
        ),
        "top1_center_error_sec": (
            abs(first["center_sec"] - t)
            if point_valid and first else None
        ),
        "top3_min_interval_distance_sec": (
            min(distance(c, t) for c in candidates)
            if point_valid and candidates else None
        ),
        "temporal_coverage_pct": (
            100 * union_duration(candidates)
            / result["duration_sec"]
        ),
        "elapsed_sec": result["elapsed_sec"]
    }


def summarize(rows):
    def average(key):
        values = [
            r[key] for r in rows
            if r[key] is not None
        ]
        return mean(values) if values else None

    def rate(key):
        value = average(key)
        return None if value is None else 100 * value

    return {
        "videos": len(rows),
        "point_reference_count": sum(
            r["reference_estimate_sec"] is not None
            for r in rows
        ),
        "interval_reference_count": sum(
            r["reference_start_sec"] is not None
            for r in rows
        ),
        "top1_hit_pct": rate("top1_hit"),
        "top3_hit_pct": rate("top3_hit"),
        "top1_overlap_pct": rate("top1_overlap"),
        "top3_overlap_pct": rate("top3_overlap"),
        "top1_center_mae_sec": average(
            "top1_center_error_sec"
        ),
        "top3_mean_interval_distance_sec": average(
            "top3_min_interval_distance_sec"
        ),
        "mean_temporal_coverage_pct": average(
            "temporal_coverage_pct"
        ),
        "mean_elapsed_sec": average("elapsed_sec")
    }


def main():
    refs = load_references()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    save_json(
        OUTPUT / "frozen_references.json",
        refs
    )

    print("=== REFERENCE VALIDATION ===")
    print("Videos:", len(refs))
    print("Verdicts:", dict(Counter(
        r["verdict"] for r in refs
    )))

    print("Interval references:", sum(
        r["collision_candidate_start_sec"] is not None
        for r in refs
    ))

    print("Point references:", sum(
        r["estimated_collision_sec"] is not None
        for r in refs
    ))

    print("Prior prediction exposure: 0")

    print("\n=== QA FIELD COMPLETENESS ===")

    completeness = {}

    for key in FIELDS:
        count = sum(
            bool(
                (r["visual_qa_reference"][key] or "").strip()
            )
            for r in refs
        )

        completeness[key] = {
            "filled": count,
            "total": len(refs),
            "coverage_pct": 100 * count / len(refs)
        }

        print(key, f"{count}/{len(refs)}")

    save_json(
        OUTPUT / "qa_field_completeness.json",
        completeness
    )

    print("\n=== REFERENCE QUALITY FLAGS ===")

    for ref in refs:
        width = ref["interval_width_sec"]

        if width is not None and width > 1.0:
            print(
                ref["sample_id"],
                "Wide interval:",
                round(width, 4)
            )

        if ref["boundary_case"]:
            print(
                ref["sample_id"],
                "Video boundary case"
            )

    methods = {
        "EXP-06A": baseline.analyze_video,
        "EXP-06D": improved.analyze_video
    }

    evaluations = []
    predictions = []
    summaries = []

    for name, method in methods.items():
        print("\n=== RUNNING", name, "===")

        method_dir = OUTPUT / name
        method_dir.mkdir()

        method_rows = []

        for i, ref in enumerate(refs, 1):
            path = DATA / ref["filename"]

            # Reference labels are not passed to the detector.
            result, scores = method(path)

            require(
                result["sample_id"] == ref["sample_id"],
                "Prediction ID mismatch"
            )

            require(
                result["decoded_frames"] == ref["frame_count"],
                "Decoded frame count mismatch"
            )

            require(
                math.isclose(result["fps"], ref["fps"]),
                "Prediction FPS mismatch"
            )

            result["experiment_id"] = name
            predictions.append(result)

            save_csv(
                method_dir / (
                    ref["sample_id"] + "_scores.csv"
                ),
                scores
            )

            row = evaluate(result, ref, name)

            method_rows.append(row)
            evaluations.append(row)

            print(
                f"[{i:02d}/20]",
                ref["sample_id"],
                "Hit:", row["top3_hit"],
                "Overlap:", row["top3_overlap"],
                "Time:", round(row["elapsed_sec"], 3),
                flush=True
            )

        subsets = {
            "all": method_rows,
            "direct": [
                r for r in method_rows
                if r["verdict"] == "direct"
            ],
            "indirect": [
                r for r in method_rows
                if r["verdict"] == "indirect"
            ],
            "viewpoint_1": [
                r for r in method_rows
                if r["viewpoint"] == "1"
            ],
            "viewpoint_3": [
                r for r in method_rows
                if r["viewpoint"] == "3"
            ]
        }

        for group, subset in subsets.items():
            summary = {
                "method": name,
                "group": group,
                **summarize(subset)
            }

            summaries.append(summary)

            print("\n=== SUMMARY", name, group, "===")
            print(json.dumps(summary, indent=2))

    save_csv(
        OUTPUT / "evaluation_per_video.csv",
        evaluations
    )

    save_csv(
        OUTPUT / "evaluation_summary.csv",
        summaries
    )

    save_json(
        OUTPUT / "candidate_predictions.json",
        predictions
    )

    save_json(
        OUTPUT / "evaluation_summary.json",
        {
            "evaluation_type": "extended_train_provisional",
            "final_evaluation_approved": False,
            "methods": summaries
        }
    )

    print("\n=== FINAL RESULT ===")
    print("Reference videos:", len(refs))
    print("Method runs:", len(predictions))
    print("Ground truth used by detector: NO")
    print("Final evaluation approved: NO")
    print("Saved:", OUTPUT)
    print("Status: PASS")


if __name__ == "__main__":
    main()
