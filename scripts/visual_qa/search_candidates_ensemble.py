"""Combine independently computed temporal candidate scores."""

import csv
import json
import math
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "visual_qa_pilot"
OUTPUT = DATA / "candidate_search_ensemble"

METHODS = {
    "global": "candidate_search",
    "local": "candidate_search_local",
    "stabilized": "candidate_search_stabilized"
}


def normalize(values):
    low = float(values.min())
    high = float(values.max())

    if high - low < 1e-12:
        return np.zeros_like(values)

    return (values - low) / (high - low)


def read_scores(folder, sample_id):
    path = DATA / folder / (
        sample_id + "_frame_scores.csv"
    )

    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Empty scores: {path.name}")

    indices = np.array([
        int(row["frame_index"])
        for row in rows
    ])

    timestamps = np.array([
        float(row["timestamp_sec"])
        for row in rows
    ])

    values = np.array([
        float(row["smoothed_score"])
        for row in rows
    ])

    if not np.isfinite(values).all():
        raise ValueError("Non-finite scores")

    return indices, timestamps, values


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    metadata = {}

    for method, folder in METHODS.items():
        path = (
            DATA / folder / "candidate_results.json"
        )

        rows = json.loads(
            path.read_text(encoding="utf-8")
        )

        metadata[method] = {
            row["sample_id"]: row for row in rows
        }

        if len(metadata[method]) != len(rows):
            raise ValueError("Duplicate sample ID")

    sample_ids = sorted(metadata["global"])

    for method in METHODS:
        if set(metadata[method]) != set(sample_ids):
            raise ValueError("Sample mismatch")

    results = []

    print("=== ENSEMBLE CANDIDATE SEARCH ===")

    for sid in sample_ids:
        start = time.perf_counter()

        base = metadata["global"][sid]
        fps = base["fps"]
        decoded = base["decoded_frames"]

        score_sets = {}
        frame_indices = None
        timestamps = None

        for method, folder in METHODS.items():
            meta = metadata[method][sid]

            if meta["decoded_frames"] != decoded:
                raise ValueError("Frame count mismatch")

            if not math.isclose(meta["fps"], fps):
                raise ValueError("FPS mismatch")

            idx, ts, values = read_scores(folder, sid)

            if frame_indices is None:
                frame_indices = idx
                timestamps = ts

                if not np.array_equal(
                    idx, np.arange(1, decoded)
                ):
                    raise ValueError("Invalid frame indices")

                if not np.allclose(ts, idx / fps):
                    raise ValueError("Invalid timestamps")
            else:
                if not np.array_equal(frame_indices, idx):
                    raise ValueError("Frame index mismatch")

                if not np.allclose(timestamps, ts):
                    raise ValueError("Timestamp mismatch")

            score_sets[method] = normalize(values)

        combined = np.mean(
            np.stack(list(score_sets.values())),
            axis=0
        )

        ranked = np.argsort(
            -combined,
            kind="stable"
        )

        candidates = []
        last_timestamp = (decoded - 1) / fps

        for i in ranked:
            if combined[i] <= 0:
                break

            center = float(timestamps[i])

            if any(
                abs(center - c["center_sec"]) < 1.0
                for c in candidates
            ):
                continue

            candidates.append({
                "rank": len(candidates) + 1,
                "center_sec": center,
                "start_sec": max(0.0, center - 0.5),
                "end_sec": min(
                    last_timestamp, center + 0.5
                ),
                "score": float(combined[i])
            })

            if len(candidates) == 3:
                break

        score_path = OUTPUT / (
            sid + "_frame_scores.csv"
        )

        with score_path.open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "frame_index",
                    "timestamp_sec",
                    "global_normalized",
                    "local_normalized",
                    "stabilized_normalized",
                    "smoothed_score"
                ]
            )

            writer.writeheader()

            for i, idx in enumerate(frame_indices):
                writer.writerow({
                    "frame_index": int(idx),
                    "timestamp_sec": float(timestamps[i]),
                    "global_normalized":
                        float(score_sets["global"][i]),
                    "local_normalized":
                        float(score_sets["local"][i]),
                    "stabilized_normalized":
                        float(score_sets["stabilized"][i]),
                    "smoothed_score": float(combined[i])
                })

        fusion_time = time.perf_counter() - start

        source_time = sum(
            metadata[m][sid]["elapsed_sec"]
            for m in METHODS
        )

        result = {
            "sample_id": sid,
            "fps": fps,
            "decoded_frames": decoded,
            "duration_sec": base["duration_sec"],
            "method": "equal_weight_score_ensemble",
            "uses_ground_truth": False,
            "weights": {
                m: 1 / len(METHODS)
                for m in METHODS
            },
            "candidate_count": len(candidates),
            "candidates": candidates,
            "fusion_elapsed_sec": fusion_time,
            "source_elapsed_sum_sec": source_time,
            "elapsed_sec": source_time + fusion_time,
            "latency_type":
                "estimated_sequential_from_cached_scores"
        }

        results.append(result)

        print("\nSample:", sid)

        for c in candidates:
            print(
                f"Rank {c['rank']}: "
                f"{c['start_sec']:.3f}s - "
                f"{c['end_sec']:.3f}s | "
                f"Center={c['center_sec']:.3f}s | "
                f"Score={c['score']:.4f}"
            )

        print("Fusion time:", round(fusion_time, 5))
        print(
            "Estimated sequential time:",
            round(result["elapsed_sec"], 4)
        )

    path = OUTPUT / "candidate_results.json"

    path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("\n=== FINAL RESULT ===")
    print("Videos:", len(results))
    print("Ground truth used for search: NO")
    print("Cached scores used: YES")
    print("Saved:", path)
    print("Status: PASS")


if __name__ == "__main__":
    main()
