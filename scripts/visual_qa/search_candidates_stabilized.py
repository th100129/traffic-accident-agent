"""Train-only baseline for temporal candidate interval search."""

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "visual_qa_pilot"
OUTPUT = DATA / "candidate_search_stabilized"



def compensate_motion(previous, current):
    points = cv2.goodFeaturesToTrack(
        previous,
        maxCorners=300,
        qualityLevel=0.01,
        minDistance=7
    )

    fallback = cv2.absdiff(current, previous)

    if points is None or len(points) < 12:
        return fallback, False

    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        previous, current, points, None
    )

    if tracked is None or status is None:
        return fallback, False

    valid = status.ravel() == 1
    src = points.reshape(-1, 2)[valid]
    dst = tracked.reshape(-1, 2)[valid]

    finite = (
        np.isfinite(src).all(axis=1)
        & np.isfinite(dst).all(axis=1)
    )

    src = src[finite]
    dst = dst[finite]

    if len(src) < 12:
        return fallback, False

    matrix, inliers = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.0
    )

    if matrix is None or inliers is None:
        return fallback, False

    if not np.isfinite(matrix).all():
        return fallback, False

    if inliers.mean() < 0.5:
        return fallback, False

    height, width = current.shape

    scale = float(np.hypot(
        matrix[0, 0], matrix[1, 0]
    ))

    translation = float(np.hypot(
        matrix[0, 2], matrix[1, 2]
    ))

    if not 0.8 <= scale <= 1.2:
        return fallback, False

    if translation > width * 0.25:
        return fallback, False

    aligned = cv2.warpAffine(
        previous,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR
    )

    mask = cv2.warpAffine(
        np.full_like(previous, 255),
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST
    )

    mask = cv2.erode(
        mask,
        np.ones((5, 5), dtype=np.uint8)
    )

    valid_pixels = mask == 255

    if valid_pixels.mean() < 0.7:
        return fallback, False

    diff = cv2.absdiff(current, aligned)

    return np.where(
        valid_pixels,
        diff.astype(np.float32),
        np.nan
    ), True


def analyze_video(path):
    start = time.perf_counter()

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path.name}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise ValueError("Invalid FPS")

    scores = []
    previous = None
    index = 0

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            gray = cv2.resize(gray, (320, 180))
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            if previous is not None:
                diff, compensated = compensate_motion(previous, gray)

                scores.append({
                    "frame_index": index,
                    "motion_compensated": compensated,
                    "timestamp_sec": index / fps,
                    "frame_difference": float(
                        np.mean(
                            sorted([
                                float(np.nanmean(tile)) if np.isfinite(tile).any() else 0.0
                                for band in np.array_split(
                                    diff, 4, axis=0
                                )
                                for tile in np.array_split(
                                    band, 4, axis=1
                                )
                            ], reverse=True)[:4]
                        )
                    )
                })

            previous = gray
            index += 1

    finally:
        cap.release()

    if not scores:
        raise RuntimeError("Insufficient decoded frames")

    values = np.array([
        row["frame_difference"] for row in scores
    ])

    padded = np.pad(values, (1, 1), mode="edge")

    smooth = np.convolve(
        padded,
        np.ones(3) / 3,
        mode="valid"
    )

    for row, value in zip(scores, smooth):
        row["smoothed_score"] = float(value)

    ranked = np.argsort(-smooth, kind="stable")

    candidates = []
    min_gap_sec = 1.0
    half_window_sec = 0.5
    last_timestamp = (index - 1) / fps

    for i in ranked:

        if smooth[i] <= 0:
            break

        center = scores[i]["timestamp_sec"]

        if any(
            abs(center - c["center_sec"]) < min_gap_sec
            for c in candidates
        ):
            continue

        candidates.append({
            "rank": len(candidates) + 1,
            "center_sec": center,
            "start_sec": max(0.0, center - half_window_sec),
            "end_sec": min(
                last_timestamp,
                center + half_window_sec
            ),
            "score": float(smooth[i])
        })

        if len(candidates) == 3:
            break

    return {
        "sample_id": path.stem,
        "fps": fps,
        "decoded_frames": index,
        "duration_sec": index / fps,
        "method": "motion_compensated_top4_grid_difference",
        "uses_ground_truth": False,
        "candidate_count": len(candidates),
        "compensation_success_frames": sum(
            row["motion_compensated"] for row in scores
        ),
        "compensation_attempts": len(scores),
        "candidates": candidates,
        "elapsed_sec": time.perf_counter() - start
    }, scores


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    paths = sorted(DATA.glob("sample_*.mp4"))

    if len(paths) != 5:
        raise RuntimeError("Expected five pilot videos")

    results = []

    print("=== MOTION COMPENSATED CANDIDATE SEARCH ===")

    for path in paths:
        result, scores = analyze_video(path)
        results.append(result)

        score_path = OUTPUT / (
            path.stem + "_frame_scores.csv"
        )

        with score_path.open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(scores[0])
            )
            writer.writeheader()
            writer.writerows(scores)

        print("\nSample:", result["sample_id"])
        print("Decoded frames:", result["decoded_frames"])

        for c in result["candidates"]:
            print(
                f"Rank {c['rank']}: "
                f"{c['start_sec']:.3f}s - "
                f"{c['end_sec']:.3f}s | "
                f"Center={c['center_sec']:.3f}s | "
                f"Score={c['score']:.4f}"
            )

        print(
            f"Elapsed: {result['elapsed_sec']:.3f}s",
            flush=True
        )

    path = OUTPUT / "candidate_results.json"

    path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("\n=== FINAL RESULT ===")
    print("Videos:", len(results))
    print("Ground truth used: NO")
    print("VLM used: NO")
    print("Saved:", path)
    print("Status: PASS")


if __name__ == "__main__":
    main()
