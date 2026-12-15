"""EXP-08A: Prompt-only collision verification experiment."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import experiment_collision_vlm as base


EXPERIMENT = "EXP-08A"

OUTPUT = (
    base.DATA / "vlm_experiments" / EXPERIMENT
)

BASE_SOURCE_SHA256 = (
    "e24aeef96417e68e4a5a5776a37652b979"
    "531f5e14c5c1877ec25af2c9e4d831"
)

SAMPLES = (
    "extended_02",
    "extended_04",
    "extended_05",
    "extended_06",
    "extended_07",
    "extended_08",
)

BASE_RUNS = (
    "1797221451458012100",
    "1797222068536113400",
    "1797225564209976700",
    "1797227400257341100",
)

ORIGINAL_BUILD_PROMPT = base.build_prompt

CONTACT_RULES = (
    "Contact verification rules: "
    "Distinguish first physical contact from subsequent "
    "falling, crouching, lying, and aftermath. "
    "A visible pedestrian near a vehicle is not proof "
    "of physical contact. "
    "Two-dimensional overlap is not proof of contact. "
    "Do not assign the first clearly visible pedestrian "
    "frame as the collision time. "
    "Do not assign a later aftermath frame to an event "
    "that may have occurred between sampled frames. "
    "Before using confirmed, verify that direct physical "
    "contact and its onset are clearly observable "
    "at the selected timestamp. "
    "If only indirect evidence exists, use suspected "
    "with collision_time=null. "
    "If visibility or temporal coverage prevents "
    "a reliable judgment, use undetermined. "
    "Do not infer a collision solely from proximity. "
    "Use not_observed only when no direct or indirect "
    "collision evidence is observed in the supplied images. "
    "Separate visible observations from inferred events. "
)


def build_prompt(images):
    original = ORIGINAL_BUILD_PROMPT(images)

    marker = "Return exactly one JSON object"

    base.require(
        original.count(marker) == 1,
        "Unexpected baseline prompt structure"
    )

    return original.replace(
        marker,
        CONTACT_RULES + marker,
        1
    )


def text_sha256(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def load_baselines():
    records = {}

    for run_id in BASE_RUNS:
        run_dir = base.OUTPUT / run_id

        base.require(
            run_dir.is_dir(),
            f"Missing baseline run: {run_id}"
        )

        for path in sorted(run_dir.glob("extended_[0-9][0-9]_EXP-07[AB].json")):
            record = json.loads(
                path.read_text(encoding="utf-8")
            )

            key = (
                record["sample_id"],
                record["experiment_id"]
            )

            base.require(
                path.name == f"{key[0]}_{key[1]}.json",
                f"Filename and record ID mismatch: {path.name}"
            )

            base.require(
                key not in records,
                f"Duplicate baseline: {key}"
            )

            records[key] = (record, path)

    expected = {
        (f"extended_{i:02d}", arm)
        for i in range(1, 21)
        for arm in ("EXP-07A", "EXP-07B")
    }

    base.require(
        set(records) == expected,
        "Baseline record set mismatch"
    )

    return records


def verify_baseline(
    old, row, path, indices, times, images
):
    checks = {
        "sample_id": row["sample_id"],
        "video_id": row["video_id"],
        "group_id": row["group_id"],
        "split": "train",
        "viewpoint": row["viewpoint"],
        "model": base.MODEL,
        "options": base.OPTIONS,
        "frame_indices": indices,
        "timestamps": times,
        "frame_budget": base.FRAME_BUDGET,
        "image_resolution": [640, 360],
        "video_sha256": base.sha256(path),
        "candidate_source_sha256":
            base.sha256(base.CANDIDATE_FILE),
        "uses_human_references": False,
        "prompt": ORIGINAL_BUILD_PROMPT(images),
    }

    for key, expected in checks.items():
        base.require(
            old.get(key) == expected,
            f"Baseline mismatch: {key}"
        )

    base.require(
        old.get("api_error") is None,
        "Baseline API error"
    )

    base.require(
        old.get("pipeline_error") is None,
        "Baseline pipeline error"
    )

    return base.validate_response(
        old["raw_response"],
        times
    )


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
        "Frozen EXP-07 source SHA256 mismatch"
    )

    manifest, candidates = base.load_inputs()
    baselines = load_baselines()

    prepared = []

    print("===== EXP-08A PREFLIGHT =====")
    print("Mode:", "DRY RUN" if args.dry_run else "RUN")
    print("Frozen EXP-07 source: VERIFIED")
    print("Human references loaded: NO")
    print("Model:", base.MODEL)
    print("Samples:", len(SAMPLES))
    print("Expected calls:", len(SAMPLES) * 2)

    for sid in SAMPLES:
        row = manifest[sid]
        pred = candidates[sid]

        path = base.DATA / row["filename"]
        fps = float(row["fps"])
        count = int(row["decoded_frames"])

        plans = {
            "EXP-07A": base.uniform_indices(count),
            "EXP-07B": base.candidate_indices(pred),
        }

        for arm, indices in plans.items():
            base.require(
                len(indices) == len(set(indices))
                == base.FRAME_BUDGET,
                "Invalid frame budget"
            )

            images = base.extract_frames(
                path, indices, fps, count
            )

            times = [
                x["timestamp_sec"] for x in images
            ]

            old, old_path = baselines[(sid, arm)]

            normalized = verify_baseline(
                old, row, path,
                indices, times, images
            )

            new_prompt = build_prompt(images)

            base.require(
                new_prompt != old["prompt"],
                "Prompt was not changed"
            )

            prepared.append({
                "row": row,
                "pred": pred,
                "path": path,
                "arm": arm,
                "indices": indices,
                "times": times,
                "images": images,
                "old": old,
                "old_path": old_path,
                "normalized": normalized,
                "new_prompt": new_prompt,
            })

            print(f"\n[{sid} / {arm}]")
            print("Indices:", indices)
            print("Times:", times)
            print(
                "Baseline collision:",
                normalized["collision_status"]
            )
            print("Baseline conditions: MATCH")
            print("Prompt changed: YES")
            print("Preflight: PASS")

    base.require(
        len(prepared) == 12,
        "Unexpected experiment count"
    )

    print("\n===== PREFLIGHT SUMMARY =====")
    print("Passed:", len(prepared))
    print("Expected:", 12)

    if args.dry_run:
        print("Model inference: NO")
        print("Original files modified: NO")
        print("Status: PASS")
        return

    run_dir = OUTPUT / str(time.time_ns())
    run_dir.mkdir(parents=True, exist_ok=False)

    # Change only the prompt builder in this process.
    base.build_prompt = build_prompt

    passed = 0
    failed = 0

    try:
        for item in prepared:
            row = item["row"]
            old = item["old"]
            arm = item["arm"]
            sid = row["sample_id"]

            print(f"\n[{sid} / {EXPERIMENT} / {arm}]")

            result = {
                "experiment_id": EXPERIMENT,
                "sampling_arm": arm,
                "sample_id": sid,
                "video_id": row["video_id"],
                "group_id": row["group_id"],
                "split": row["split"],
                "viewpoint": row["viewpoint"],
                "model": base.MODEL,
                "options": base.OPTIONS,
                "frame_indices": item["indices"],
                "timestamps": item["times"],
                "frame_budget": base.FRAME_BUDGET,
                "image_resolution": [640, 360],
                "video_sha256": old["video_sha256"],
                "candidate_source_sha256":
                    old["candidate_source_sha256"],
                "cached_candidate_elapsed_sec":
                    old["cached_candidate_elapsed_sec"],
                "baseline_record": str(item["old_path"]),
                "baseline_record_sha256":
                    base.sha256(item["old_path"]),
                "baseline_source_sha256":
                    BASE_SOURCE_SHA256,
                "experiment_source_sha256":
                    base.sha256(Path(__file__)),
                "baseline_prompt_sha256":
                    text_sha256(old["prompt"]),
                "prompt_sha256":
                    text_sha256(item["new_prompt"]),
                "baseline_normalized_response":
                    item["normalized"],
                "uses_human_references": False,
                "development_diagnostic": True,
                "changed_variable": "prompt_only",
            }

            try:
                result.update(
                    base.infer(item["images"])
                )

                base.require(
                    result["prompt"] == item["new_prompt"],
                    "Unexpected inference prompt"
                )

            except Exception as exc:
                result.update({
                    "status": "FAIL",
                    "pipeline_error": repr(exc),
                    "parsed_response": None,
                })

            output = (
                run_dir /
                f"{sid}_{EXPERIMENT}_{arm}.json"
            )

            with output.open("x", encoding="utf-8") as f:
                json.dump(
                    result, f,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False
                )

            print("\nStatus:", result["status"])
            print("Saved:", output)

            if result["status"] == "PASS":
                passed += 1
            else:
                failed += 1

    finally:
        base.build_prompt = ORIGINAL_BUILD_PROMPT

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
