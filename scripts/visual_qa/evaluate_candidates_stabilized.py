"""Evaluate candidate intervals against provisional pilot references."""

import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "visual_qa_pilot"
OUTPUT = DATA / "candidate_search_stabilized"

# Provisional pilot reference snapshot.
# Frame indices are zero-based.
# These references are not approved training labels.
REFERENCES = {
    "sample_01": {
        "start": 66 / 15,
        "estimate": 67 / 15,
        "end": 79 / 15,
        "quality": "indirect_review_required"
    },
    "sample_02": {
        "start": 107 / 15,
        "estimate": 111 / 15,
        "end": 115 / 15,
        "quality": "indirect"
    },
    "sample_03": {
        "start": 75 / 15,
        "estimate": 79 / 15,
        "end": 80 / 15,
        "quality": "direct_provisional"
    },
    "sample_04": {
        "start": 119 / 15,
        "estimate": 122 / 15,
        "end": 137 / 15,
        "quality": "direct_review_required"
    },
    "sample_05": {
        "start": None,
        "estimate": None,
        "end": None,
        "quality": "undetermined"
    }
}

EPS = 1e-8


def contains(candidate, t):
    return (
        candidate["start_sec"] - EPS
        <= t
        <= candidate["end_sec"] + EPS
    )


def overlaps(candidate, ref):
    return (
        candidate["start_sec"] <= ref["end"] + EPS
        and candidate["end_sec"] >= ref["start"] - EPS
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

    if not intervals:
        return 0.0

    left, right = intervals[0]
    total = 0.0

    for a, b in intervals[1:]:
        if a <= right:
            right = max(right, b)
        else:
            total += right - left
            left, right = a, b

    return total + right - left


def main():
    results = json.loads(
        (OUTPUT / "candidate_results.json").read_text(
            encoding="utf-8"
        )
    )

    rows = []

    print("=== PROVISIONAL CANDIDATE EVALUATION ===")

    for result in results:
        sid = result["sample_id"]
        ref = REFERENCES[sid]
        t = ref["estimate"]

        candidates = sorted(
            result["candidates"],
            key=lambda x: x["rank"]
        )

        top3 = candidates[:3]
        valid = t is not None

        coverage = (
            100 * union_duration(top3)
            / result["duration_sec"]
        )

        row = {
            "sample_id": sid,
            "reference_quality": ref["quality"],
            "reference_estimate_sec": t,
            "evaluation_eligible": valid,
            "top1_hit": (
                int(bool(top3) and contains(top3[0], t))
                if valid else None
            ),
            "top3_hit": (
                int(any(contains(c, t) for c in top3))
                if valid else None
            ),
            "top1_overlap": (
                int(bool(top3) and overlaps(top3[0], ref))
                if valid else None
            ),
            "top3_overlap": (
                int(any(overlaps(c, ref) for c in top3))
                if valid else None
            ),
            "top1_center_error_sec": (
                abs(top3[0]["center_sec"] - t)
                if valid and top3 else None
            ),
            "top3_min_interval_distance_sec": (
                min(distance(c, t) for c in top3)
                if valid and top3 else None
            ),
            "temporal_coverage_pct": coverage,
            "elapsed_sec": result["elapsed_sec"]
        }

        rows.append(row)

        print("\nSample:", sid)

        if not valid:
            print("Evaluation: EXCLUDED")
            print("Reason:", ref["quality"])
        else:
            print("Top-1 hit:", row["top1_hit"])
            print("Top-3 hit:", row["top3_hit"])
            print("Top-1 overlap:", row["top1_overlap"])
            print("Top-3 overlap:", row["top3_overlap"])
            print("Center error:",
                  row["top1_center_error_sec"])
            print("Interval distance:",
                  row["top3_min_interval_distance_sec"])

        print("Temporal coverage:", round(coverage, 4))
        print("Elapsed:", round(result["elapsed_sec"], 4))

    valid_rows = [
        row for row in rows
        if row["evaluation_eligible"]
    ]

    if not valid_rows:
        raise RuntimeError("No evaluable references")

    def avg(key, items):
        values = [
            row[key] for row in items
            if row[key] is not None
        ]
        return mean(values) if values else None

    summary = {
        "total_videos": len(rows),
        "evaluated_videos": len(valid_rows),
        "excluded_videos": len(rows) - len(valid_rows),
        "reference_coverage_pct":
            100 * len(valid_rows) / len(rows),
        "top1_hit_pct":
            100 * avg("top1_hit", valid_rows),
        "top3_hit_pct":
            100 * avg("top3_hit", valid_rows),
        "top1_overlap_pct":
            100 * avg("top1_overlap", valid_rows),
        "top3_overlap_pct":
            100 * avg("top3_overlap", valid_rows),
        "top1_center_mae_sec":
            avg("top1_center_error_sec", valid_rows),
        "top3_mean_interval_distance_sec":
            avg("top3_min_interval_distance_sec",
                valid_rows),
        "mean_temporal_coverage_pct":
            avg("temporal_coverage_pct", rows),
        "mean_elapsed_sec":
            avg("elapsed_sec", rows),
        "evaluation_type": "exploratory_provisional",
        "final_evaluation_approved": False
    }

    with (OUTPUT / "candidate_evaluation.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    (OUTPUT / "candidate_evaluation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("Status: PASS")


if __name__ == "__main__":
    main()
