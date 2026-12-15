"""EXP-09A: Video-only risk factor extraction."""

import argparse
import base64
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import experiment_collision_vlm as base


EXPERIMENT = "EXP-09A"
OUTPUT = base.DATA / "vlm_experiments" / EXPERIMENT

SAMPLES = (
    "extended_01",
    "extended_02",
    "extended_08",
    "extended_11",
    "extended_13",
    "extended_19",
)

BASE_SOURCE_SHA256 = (
    "e24aeef96417e68e4a5a5776a37652b979"
    "531f5e14c5c1877ec25af2c9e4d831"
)

OPTIONS = {
    **base.OPTIONS,
    "num_predict": 512,
}

CATEGORIES = {
    "pedestrian_behavior",
    "vehicle_behavior",
    "visibility_occlusion",
    "road_environment",
    "vehicle_pedestrian_interaction",
}

KEYS = {
    "risk_status",
    "risk_factors",
    "uncertainty",
}

FACTOR_KEYS = {
    "category",
    "description",
    "evidence_times",
    "evidence",
}


def build_prompt(images):
    times = [
        x["timestamp_sec"] for x in images
    ]

    return (
        "Analyze the supplied traffic video frames "
        "in chronological order. "
        "The camera may be mounted on a moving vehicle "
        "or an external observer vehicle.\n"

        f"Frame timestamps in seconds: {times}\n"

        "Identify up to three distinct observable "
        "vehicle-pedestrian risk factors. "
        "Do not assume a collision occurred. "
        "A collision timestamp is not required.\n"

        "Allowed categories:\n"
        "pedestrian_behavior: observable pedestrian "
        "movement creating a potential conflict.\n"
        "vehicle_behavior: observable vehicle movement "
        "creating a potential conflict.\n"
        "visibility_occlusion: low environmental light "
        "or physical objects obscuring relevant road users.\n"
        "road_environment: observable physical road "
        "conditions relevant to risk.\n"
        "vehicle_pedestrian_interaction: observable "
        "path conflict, approach, or close proximity.\n"

        "Rules:\n"
        "1. Report only visible, specific observations. "
        "Ordinary movement alone is not a risk factor.\n"
        "2. Do not infer fault, negligence, intention, "
        "awareness, traffic violations, injury, "
        "or numerical vehicle speed.\n"
        "3. Do not infer physical distance or speed "
        "solely from image size or camera motion.\n"
        "4. Motion or change claims require evidence "
        "from at least two sampled frames.\n"
        "5. Distinguish environmental low light or "
        "physical occlusion from camera limitations. "
        "Camera angle, image quality, and sparse sampling "
        "belong in uncertainty.\n"
        "6. Each factor must describe one distinct risk "
        "and cite visible evidence. Avoid duplicates.\n"
        "7. Copy evidence timestamps from the supplied "
        "timestamps. Never invent timestamps.\n"
        "8. Use observed only when at least one factor "
        "is supported by visible evidence.\n"
        "9. Use not_observed when the supplied frames "
        "show no identifiable risk factor. "
        "This does not mean the full video is risk-free.\n"
        "10. Use undetermined when insufficient "
        "visibility or temporal coverage prevents "
        "a reliable assessment.\n"

        "Return exactly one JSON object with keys "
        "risk_status, risk_factors, uncertainty.\n"

        "risk_status must be observed, "
        "not_observed, or undetermined.\n"

        "risk_factors must be an array of zero to "
        "three objects. Each object must contain exactly "
        "category, description, evidence_times, evidence.\n"

        "For observed, include at least one factor. "
        "For other statuses, return an empty array.\n"

        "Use one allowed category per factor. "
        "Description and evidence must each be "
        "at most 20 English words. "
        "Evidence_times must be a nonempty array "
        "of unique supplied numeric timestamps.\n"

        "Uncertainty must be a nonempty string "
        "of at most 20 English words. "
        "Acknowledge relevant limitations of "
        "sparse frame sampling.\n"

        "Return JSON only."
    )


def normalize_time(value, times):
    base.require(
        type(value) in (int, float)
        and math.isfinite(value),
        "Invalid numeric timestamp"
    )

    matches = [
        t for t in times
        if (
            abs(value - t) <= 1e-6
            or abs(value - round(t, 3)) <= 1e-9
            or abs(value - round(t, 2)) <= 1e-9
        )
    ]

    base.require(
        len(matches) == 1,
        "Timestamp does not uniquely match "
        "a sampled frame"
    )

    return matches[0]


def check_text(value, key, limit=20):
    base.require(
        isinstance(value, str) and value.strip(),
        "Missing text: " + key
    )

    base.require(
        len(value.split()) <= limit,
        "Text too long: " + key
    )


def validate_response(raw, times):
    obj = json.loads(
        raw,
        parse_constant=base.reject_constant,
        object_pairs_hook=base.unique_object
    )

    base.require(
        isinstance(obj, dict) and set(obj) == KEYS,
        "Unexpected or missing top-level keys"
    )

    status = obj["risk_status"]
    factors = obj["risk_factors"]

    base.require(
        status in (
            "observed",
            "not_observed",
            "undetermined"
        ),
        "Invalid risk status"
    )

    base.require(
        isinstance(factors, list)
        and len(factors) <= 3,
        "Invalid factor list"
    )

    if status == "observed":
        base.require(
            bool(factors),
            "Observed without factors"
        )
    else:
        base.require(
            not factors,
            "Abstention contains factors"
        )

    check_text(obj["uncertainty"], "uncertainty")

    seen = set()

    for factor in factors:
        base.require(
            isinstance(factor, dict)
            and set(factor) == FACTOR_KEYS,
            "Invalid factor keys"
        )

        category = factor["category"]

        base.require(
            isinstance(category, str)
            and category in CATEGORIES,
            "Invalid risk category"
        )

        check_text(
            factor["description"], "description"
        )

        check_text(
            factor["evidence"], "evidence"
        )

        evidence_times = factor["evidence_times"]

        base.require(
            isinstance(evidence_times, list)
            and bool(evidence_times),
            "Missing evidence timestamps"
        )

        normalized = [
            normalize_time(t, times)
            for t in evidence_times
        ]

        base.require(
            len(normalized) == len(set(normalized)),
            "Duplicate evidence timestamp"
        )

        factor["evidence_times"] = sorted(normalized)

        signature = (
            category,
            " ".join(
                factor["description"].lower().split()
            ),
        )

        base.require(
            signature not in seen,
            "Duplicate risk factor"
        )

        seen.add(signature)

    return obj


def self_test():
    times = [
        0.0, 2.466667, 4.933333,
        7.466667, 9.933333
    ]

    valid = {
        "risk_status": "observed",
        "risk_factors": [
            {
                "category": "visibility_occlusion",
                "description":
                    "A vehicle obscures a pedestrian.",
                "evidence_times": [2.47, 4.933],
                "evidence":
                    "The pedestrian emerges from behind a vehicle."
            }
        ],
        "uncertainty":
            "Sparse sampling limits observation."
    }

    parsed = validate_response(
        json.dumps(valid), times
    )

    base.require(
        parsed["risk_factors"][0]["evidence_times"]
        == [2.466667, 4.933333],
        "Timestamp normalization failed"
    )

    passed = 1

    for status in ("not_observed", "undetermined"):
        obj = {
            "risk_status": status,
            "risk_factors": [],
            "uncertainty": "Limited observation."
        }

        validate_response(json.dumps(obj), times)
        passed += 1

    def expect_fail(obj, name):
        try:
            validate_response(json.dumps(obj), times)
        except (ValueError, TypeError):
            return

        raise RuntimeError(
            "Validator accepted invalid case: " + name
        )

    cases = []

    obj = copy.deepcopy(valid)
    obj["risk_factors"] = []
    cases.append(("observed_empty", obj))

    obj = copy.deepcopy(valid)
    obj["risk_status"] = "undetermined"
    cases.append(("abstention_with_factor", obj))

    obj = copy.deepcopy(valid)
    obj["risk_factors"][0]["category"] = "driver_fault"
    cases.append(("invalid_category", obj))

    obj = copy.deepcopy(valid)
    obj["risk_factors"][0]["evidence_times"] = [3.0]
    cases.append(("unsampled_time", obj))

    obj = copy.deepcopy(valid)
    obj["risk_factors"][0]["evidence_times"] = [True]
    cases.append(("boolean_time", obj))

    obj = copy.deepcopy(valid)
    obj["risk_factors"][0]["evidence_times"] = [2.5]
    cases.append(("one_decimal_time", obj))

    obj = copy.deepcopy(valid)
    obj["risk_factors"][0]["evidence_times"] = []
    cases.append(("empty_evidence_times", obj))

    obj = copy.deepcopy(valid)
    obj["risk_factors"][0]["evidence_times"] = [
        2.47, 2.466667
    ]
    cases.append(("duplicate_normalized_time", obj))

    obj = copy.deepcopy(valid)
    obj["risk_factors"].append(
        copy.deepcopy(obj["risk_factors"][0])
    )
    cases.append(("duplicate_factor", obj))

    obj = copy.deepcopy(valid)
    obj["risk_factors"] *= 4
    cases.append(("too_many_factors", obj))

    obj = copy.deepcopy(valid)
    obj["risk_factors"][0]["description"] = ""
    cases.append(("empty_description", obj))

    obj = copy.deepcopy(valid)
    obj["extra"] = "unexpected"
    cases.append(("extra_key", obj))

    obj = copy.deepcopy(valid)
    obj["uncertainty"] = ""
    cases.append(("empty_uncertainty", obj))

    obj = copy.deepcopy(valid)
    obj["risk_factors"][0]["evidence_times"] = [
        float("nan")
    ]
    cases.append(("nonfinite_time", obj))

    for name, obj in cases:
        expect_fail(obj, name)
        passed += 1

    print("Validator self-tests:", passed, "PASS")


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

    self_test()

    manifest, _ = base.load_inputs()
    prepared = []

    print("\n===== EXP-09A PREFLIGHT =====")
    print("Mode:", "DRY RUN" if args.dry_run else "RUN")
    print("Model:", base.MODEL)
    print("Options:", OPTIONS)
    print("Human references loaded: NO")
    print("Accident labels in prompt: NO")
    print("Candidate information in prompt: NO")
    print("Expected calls:", len(SAMPLES))

    for sid in SAMPLES:
        row = manifest[sid]

        base.require(
            row["split"] == "train",
            "Non-train development sample"
        )

        path = base.DATA / row["filename"]
        fps = float(row["fps"])
        count = int(row["decoded_frames"])

        indices = base.uniform_indices(count)

        base.require(
            len(indices) == len(set(indices)) == 5,
            "Invalid frame budget"
        )

        images = base.extract_frames(
            path, indices, fps, count
        )

        times = [
            x["timestamp_sec"] for x in images
        ]

        prompt = build_prompt(images)

        record = {
            "experiment_id": EXPERIMENT,
            "sample_id": sid,
            "video_id": row["video_id"],
            "group_id": row["group_id"],
            "split": row["split"],
            "viewpoint": row["viewpoint"],
            "model": base.MODEL,
            "options": dict(OPTIONS),
            "frame_budget": 5,
            "image_resolution": [640, 360],
            "frame_indices": indices,
            "timestamps": times,
            "sampling_strategy": "uniform_5",
            "video_sha256": base.sha256(path),
            "jpeg_sha256": [
                hashlib.sha256(
                    base64.b64decode(x["base64"])
                ).hexdigest()
                for x in images
            ],
            "prompt_sha256": hashlib.sha256(
                prompt.encode("utf-8")
            ).hexdigest(),
            "baseline_source_sha256":
                BASE_SOURCE_SHA256,
            "experiment_source_sha256":
                base.sha256(Path(__file__)),
            "uses_human_references": False,
            "uses_accident_labels": False,
            "uses_candidate_guidance": False,
            "development_diagnostic": True,
            "semantic_review_status": "pending",
            "eligible_for_training": False,
            "eligible_for_final_evaluation": False,
        }

        prepared.append((record, images))

        print(f"\n[{sid}]")
        print("Viewpoint:", row["viewpoint"])
        print("Indices:", indices)
        print("Times:", times)
        print("Preflight: PASS")

    base.require(
        len(prepared) == len(SAMPLES),
        "Unexpected call count"
    )

    base.require(
        len({
            r["group_id"] for r, _ in prepared
        }) == len(SAMPLES),
        "Duplicate development group"
    )

    print("\n===== PREFLIGHT SUMMARY =====")
    print("Passed:", len(prepared))
    print("Expected:", len(SAMPLES))

    if args.dry_run:
        print("Model inference: NO")
        print("Original files modified: NO")
        print("Status: PASS")
        return

    run_dir = OUTPUT / str(time.time_ns())
    run_dir.mkdir(parents=True, exist_ok=False)

    original_prompt = base.build_prompt
    original_validator = base.validate_response
    original_options = base.OPTIONS

    passed = 0
    failed = 0

    try:
        base.build_prompt = build_prompt
        base.validate_response = validate_response
        base.OPTIONS = dict(OPTIONS)

        for record, images in prepared:
            sid = record["sample_id"]

            print(f"\n[{sid} / EXP-09A]")

            try:
                result = base.infer(images)
                record.update(result)

                actual_hash = hashlib.sha256(
                    result["prompt"].encode("utf-8")
                ).hexdigest()

                base.require(
                    actual_hash == record["prompt_sha256"],
                    "Inference prompt mismatch"
                )

            except Exception as exc:
                record.update({
                    "status": "FAIL",
                    "pipeline_error": repr(exc),
                    "parsed_response": None,
                })

            output = (
                run_dir / f"{sid}_EXP-09A.json"
            )

            with output.open("x", encoding="utf-8") as f:
                json.dump(
                    record,
                    f,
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

    finally:
        base.build_prompt = original_prompt
        base.validate_response = original_validator
        base.OPTIONS = original_options

    base.require(
        base.sha256(source) == BASE_SOURCE_SHA256,
        "Original source changed"
    )

    print("\n===== FINAL SUMMARY =====")
    print("Passed:", passed)
    print("Failed:", failed)
    print("Saved:", run_dir)
    print("Human references loaded: NO")
    print("Semantic review: PENDING")
    print("Original files modified: NO")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
