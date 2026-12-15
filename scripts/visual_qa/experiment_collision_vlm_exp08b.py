"""EXP-08B: Local consecutive-frame diagnostic."""

import argparse
import base64
import hashlib
import json
import time
from pathlib import Path

import experiment_collision_vlm as base


EXPERIMENT = "EXP-08B"
OUTPUT = base.DATA / "vlm_experiments" / EXPERIMENT

SAMPLES = ("extended_04", "extended_08")

BASE_SOURCE_SHA256 = (
    "e24aeef96417e68e4a5a5776a37652b979"
    "531f5e14c5c1877ec25af2c9e4d831"
)

BASE_RUN = base.OUTPUT / "1797222068536113400"


def local_indices(center_sec, fps, count):
    center = round(center_sec * fps)
    center = max(0, min(count - 1, center))

    start = max(0, min(count - 5, center - 2))

    return center, list(range(start, start + 5))


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")

    args = parser.parse_args()

    source = Path(base.__file__)

    base.require(
        base.sha256(source) == BASE_SOURCE_SHA256,
        "Frozen EXP-07 source mismatch"
    )

    base.require(
        base.FRAME_BUDGET == 5,
        "Unexpected frame budget"
    )

    manifest, candidates = base.load_inputs()
    candidate_hash = base.sha256(base.CANDIDATE_FILE)

    prepared = []

    print("===== EXP-08B PREFLIGHT =====")
    print("Mode:", "DRY RUN" if args.dry_run else "RUN")
    print("Model:", base.MODEL)
    print("Human references loaded: NO")
    print("Prompt: Original EXP-07")
    print("Validator: Frozen v3")
    print("Expected calls: 6")

    for sid in SAMPLES:
        row = manifest[sid]
        pred = candidates[sid]

        path = base.DATA / row["filename"]
        fps = float(row["fps"])
        count = int(row["decoded_frames"])

        video_hash = base.sha256(path)

        old_path = BASE_RUN / f"{sid}_EXP-07B.json"

        old = json.loads(
            old_path.read_text(encoding="utf-8")
        )

        checks = {
            "sample_id": sid,
            "experiment_id": "EXP-07B",
            "video_id": row["video_id"],
            "group_id": row["group_id"],
            "split": "train",
            "model": base.MODEL,
            "options": base.OPTIONS,
            "frame_budget": 5,
            "image_resolution": [640, 360],
            "video_sha256": video_hash,
            "candidate_source_sha256": candidate_hash,
            "uses_human_references": False,
        }

        for key, expected in checks.items():
            base.require(
                old.get(key) == expected,
                f"{sid}: Baseline mismatch: {key}"
            )

        seen = set()

        for c in sorted(
            pred["candidates"],
            key=lambda x: x["rank"]
        ):
            rank = c["rank"]

            center, indices = local_indices(
                c["center_sec"], fps, count
            )

            base.require(
                len(indices) == len(set(indices)) == 5,
                "Invalid frame budget"
            )

            base.require(
                all(0 <= i < count for i in indices),
                "Frame out of range"
            )

            base.require(
                all(
                    b - a == 1
                    for a, b in zip(indices, indices[1:])
                ),
                "Non-consecutive frames"
            )

            base.require(
                center in indices,
                "Candidate center missing"
            )

            base.require(
                tuple(indices) not in seen,
                "Duplicate local window"
            )

            seen.add(tuple(indices))

            images = base.extract_frames(
                path, indices, fps, count
            )

            times = [
                x["timestamp_sec"] for x in images
            ]

            jpeg_hashes = [
                hashlib.sha256(
                    base64.b64decode(x["base64"])
                ).hexdigest()
                for x in images
            ]

            record = {
                "experiment_id": EXPERIMENT,
                "sample_id": sid,
                "video_id": row["video_id"],
                "group_id": row["group_id"],
                "split": row["split"],
                "viewpoint": row["viewpoint"],
                "model": base.MODEL,
                "options": base.OPTIONS,
                "frame_budget": 5,
                "image_resolution": [640, 360],
                "frame_indices": indices,
                "timestamps": times,
                "jpeg_sha256": jpeg_hashes,
                "candidate_rank": rank,
                "candidate_center_frame": center,
                "candidate_center_sec": c["center_sec"],
                "coarse_candidate": c,
                "local_window_span_sec":
                    times[-1] - times[0],
                "video_sha256": video_hash,
                "candidate_source_sha256":
                    candidate_hash,
                "cached_candidate_elapsed_sec":
                    pred["elapsed_sec"],
                "baseline_source_sha256":
                    BASE_SOURCE_SHA256,
                "experiment_source_sha256":
                    base.sha256(Path(__file__)),
                "baseline_record_sha256":
                    base.sha256(old_path),
                "sampling_strategy":
                    "candidate_center_consecutive_5",
                "development_diagnostic": True,
                "uses_human_references": False,
            }

            prepared.append((record, images))

            print(f"\n[{sid} / rank {rank}]")
            print("Center:", center)
            print("Indices:", indices)
            print("Times:", times)
            print("Window span:", times[-1] - times[0])
            print("Baseline conditions: MATCH")
            print("Preflight: PASS")

    base.require(
        len(prepared) == 6,
        "Unexpected call count"
    )

    print("\n===== PREFLIGHT SUMMARY =====")
    print("Passed:", len(prepared))
    print("Expected:", 6)

    if args.dry_run:
        print("Model inference: NO")
        print("Original files modified: NO")
        print("Status: PASS")
        return

    run_dir = OUTPUT / str(time.time_ns())
    run_dir.mkdir(parents=True, exist_ok=False)

    passed = 0
    failed = 0

    for record, images in prepared:
        sid = record["sample_id"]
        rank = record["candidate_rank"]

        print(f"\n[{sid} / EXP-08B / rank {rank}]")

        try:
            record.update(base.infer(images))

        except Exception as exc:
            record.update({
                "status": "FAIL",
                "pipeline_error": repr(exc),
                "parsed_response": None,
            })

        output = (
            run_dir /
            f"{sid}_EXP-08B_rank{rank}.json"
        )

        with output.open("x", encoding="utf-8") as f:
            json.dump(
                record, f,
                ensure_ascii=False,
                indent=2,
                allow_nan=False
            )

        print("\nStatus:", record["status"])
        print("Saved:", output)

        if record["status"] == "PASS":
            passed += 1
        else:
            failed += 1

    print("\n===== FINAL SUMMARY =====")
    print("Passed:", passed)
    print("Failed:", failed)
    print("Saved:", run_dir)
    print("Human references loaded: NO")
    print("Original files modified: NO")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
