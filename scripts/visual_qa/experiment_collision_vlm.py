"""EXP-07: Controlled comparison of VLM frame sampling strategies."""

import argparse
import base64
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from urllib import request

import cv2

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "visual_qa_extended"
CANDIDATE_FILE = (
    DATA / "evaluation" / "20261211_170453_108739"
    / "candidate_predictions.json"
)
OUTPUT = DATA / "vlm_experiments" / "EXP-07"

MODEL = "qwen3.5:4b-q4_K_M"
API = "http://localhost:11434/api/generate"
FRAME_BUDGET = 5

OPTIONS = {
    "num_ctx": 8192,
    "num_predict": 256,
    "temperature": 0,
    "seed": 42,
}

KEYS = {
    "collision_status",
    "collision_time",
    "candidate_start",
    "candidate_end",
    "contact_visible",
    "evidence_times",
    "evidence",
    "uncertainty",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs():
    with (DATA / "extended_manifest.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    require(len(rows) == 20, "Expected 20 manifest rows")

    manifest = {r["sample_id"]: r for r in rows}

    require(len(manifest) == 20, "Duplicate sample IDs")
    require(
        len({r["group_id"] for r in rows}) == 20,
        "Duplicate group IDs"
    )
    require(
        all(r["split"] == "train" for r in rows),
        "Non-train sample detected"
    )

    raw = json.loads(
        CANDIDATE_FILE.read_text(encoding="utf-8-sig")
    )

    selected = [
        r for r in raw
        if r["experiment_id"] == "EXP-06D"
    ]

    candidates = {r["sample_id"]: r for r in selected}

    require(len(selected) == 20, "Expected 20 EXP-06D records")
    require(len(candidates) == 20, "Duplicate candidate IDs")
    require(
        set(manifest) == set(candidates),
        "Manifest/candidate ID mismatch"
    )

    for sid, row in manifest.items():
        pred = candidates[sid]
        fps = float(row["fps"])
        count = int(row["decoded_frames"])

        require(math.isfinite(fps) and fps > 0, sid)
        require(count >= FRAME_BUDGET, sid)
        require(pred["uses_ground_truth"] is False, sid)
        require(
            pred["method"] ==
            "motion_compensated_top4_grid_difference",
            sid
        )
        require(
            math.isclose(float(pred["fps"]), fps),
            sid + ": FPS mismatch"
        )
        require(
            pred["decoded_frames"] == count,
            sid + ": frame count mismatch"
        )
        require(
            row["filename"] == sid + ".mp4",
            sid + ": filename mismatch"
        )
        require(
            (DATA / row["filename"]).is_file(),
            sid + ": missing video"
        )

        items = pred["candidates"]

        require(
            len(items) == pred["candidate_count"] == 3,
            sid + ": invalid candidate count"
        )
        require(
            sorted(c["rank"] for c in items) == [1, 2, 3],
            sid + ": invalid ranks"
        )

        for c in items:
            start = c["start_sec"]
            center = c["center_sec"]
            end = c["end_sec"]

            require(
                all(math.isfinite(x) for x in (start, center, end)),
                sid + ": non-finite timestamp"
            )
            require(
                0 <= start <= center <= end <= (count - 1) / fps + 1e-8,
                sid + ": invalid candidate interval"
            )

    return manifest, candidates


def uniform_indices(count):
    return [
        round(i * (count - 1) / (FRAME_BUDGET - 1))
        for i in range(FRAME_BUDGET)
    ]


def candidate_indices(pred):
    count = pred["decoded_frames"]
    fps = pred["fps"]

    chosen = {0, count - 1}

    for c in sorted(pred["candidates"], key=lambda x: x["rank"]):
        index = round(c["center_sec"] * fps)
        chosen.add(max(0, min(count - 1, index)))

    # Deterministic coverage fill if a candidate duplicates an endpoint.
    while len(chosen) < FRAME_BUDGET:
        remaining = [i for i in range(count) if i not in chosen]
        index = max(
            remaining,
            key=lambda i: (min(abs(i - j) for j in chosen), -i)
        )
        chosen.add(index)

    return sorted(chosen)


def extract_frames(path, indices, expected_fps, expected_count):
    cap = cv2.VideoCapture(str(path))

    try:
        require(cap.isOpened(), "Cannot open video")

        fps = cap.get(cv2.CAP_PROP_FPS)
        require(
            math.isfinite(fps) and
            math.isclose(fps, expected_fps, rel_tol=1e-5),
            "Video FPS mismatch"
        )

        images = []
        wanted = set(indices)
        index = 0

        # Sequential decoding avoids inaccurate random seeks.
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            if index in wanted:
                frame = cv2.resize(frame, (640, 360))
                ok, encoded = cv2.imencode(".jpg", frame)
                require(ok, "JPEG encoding failed")

                images.append({
                    "frame_index": index,
                    "timestamp_sec": round(index / fps, 6),
                    "base64": base64.b64encode(
                        encoded.tobytes()
                    ).decode("ascii"),
                })

            index += 1

        require(index == expected_count, "Decoded frame count mismatch")
        require(len(images) == FRAME_BUDGET, "Missing frames")

        return images

    finally:
        cap.release()


def build_prompt(images):
    times = ", ".join(
        f"{x['timestamp_sec']:.6f}" for x in images
    )

    return (
        f"Analyze chronological video images at seconds: {times}. "
        "Each timestamp corresponds to one image in order. "
        "Find the earliest observable physical contact between "
        "a vehicle and a pedestrian. "
        "Do not assume a collision occurred. "
        "If recorded by a vehicle, the ego vehicle may be outside "
        "the visible image. Consider camera motion and occlusion. "
        "Image overlap, falling, or sudden motion alone do not prove contact. "
        "Use only visible evidence. "
        "Return exactly one JSON object with these keys: "
        "collision_status, collision_time, candidate_start, "
        "candidate_end, contact_visible, evidence_times, evidence, uncertainty. "
        "collision_status must be confirmed, suspected, undetermined, "
        "or not_observed. "
        "confirmed requires directly visible physical contact, "
        "contact_visible=true, and a sampled collision_time. "
        "suspected requires indirect evidence, contact_visible=false, "
        "and collision_time=null. "
        "For confirmed or suspected, provide sampled candidate_start "
        "and candidate_end bracketing possible first contact. "
        "For undetermined or not_observed, collision_time, "
        "candidate_start and candidate_end must be null. "
        "contact_visible must be true, false, or null. "
        "All non-null times must be numbers copied from the supplied times. "
        "evidence_times must be an array of sampled times. "
        "Describe visible evidence in at most 20 words. "
        "Describe uncertainty in at most 10 words. "
        "Never invent a timestamp. Sparse sampling can miss contact. "
        "not_observed does not establish that no collision occurred. "
        "Return JSON only."
    )


def reject_constant(value):
    raise ValueError("Non-finite JSON constant: " + value)


def unique_object(pairs):
    result = {}

    for key, value in pairs:
        require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value

    return result


def validate_response(raw, times):
    obj = json.loads(
        raw,
        parse_constant=reject_constant,
        object_pairs_hook=unique_object
    )

    require(isinstance(obj, dict), "Expected JSON object")
    require(set(obj) == KEYS, "Unexpected or missing keys")

    status = obj["collision_status"]

    require(
        status in (
            "confirmed", "suspected",
            "undetermined", "not_observed"
        ),
        "Invalid collision status"
    )

    def normalize_time(value):
        require(
            type(value) in (int, float) and math.isfinite(value),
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

        require(
            len(matches) == 1,
            "Timestamp does not uniquely match a sampled frame"
        )

        return matches[0]

    for key in ("collision_time", "candidate_start", "candidate_end"):
        if obj[key] is not None:
            obj[key] = normalize_time(obj[key])

    require(
        isinstance(obj["evidence_times"], list),
        "Invalid evidence_times"
    )

    obj["evidence_times"] = [
        normalize_time(t) for t in obj["evidence_times"]
    ]

    def valid_time(value):
        return (
            type(value) in (int, float)
            and math.isfinite(value)
            and value in times
        )

    for key in ("collision_time", "candidate_start", "candidate_end"):
        value = obj[key]
        require(
            value is None or valid_time(value),
            "Invalid timestamp: " + key
        )

    visible = obj["contact_visible"]

    require(
        visible is None or type(visible) is bool,
        "Invalid contact_visible"
    )

    evidence_times = obj["evidence_times"]

    require(isinstance(evidence_times, list), "Invalid evidence_times")
    require(
        all(valid_time(t) for t in evidence_times),
        "Unsampled evidence timestamp"
    )

    require(
        len(evidence_times) == len(set(evidence_times)),
        "Duplicate evidence timestamp"
    )

    for key, limit in (("evidence", 20), ("uncertainty", 10)):
        require(
            isinstance(obj[key], str) and obj[key].strip(),
            "Missing text: " + key
        )
        require(
            len(obj[key].split()) <= limit,
            "Text too long: " + key
        )

    t = obj["collision_time"]
    start = obj["candidate_start"]
    end = obj["candidate_end"]

    if status in ("confirmed", "suspected"):
        require(start is not None and end is not None, "Missing interval")
        require(start <= end, "Reversed interval")
        require(bool(evidence_times), "Missing evidence timestamps")

        if status == "confirmed":
            require(visible is True, "Contact not directly visible")
            require(t is not None and start <= t <= end, "Invalid point")
            require(
                any(abs(t - e) <= 1e-6 for e in evidence_times),
                "Collision time missing from evidence"
            )
        else:
            require(visible is False, "Invalid suspected visibility")
            require(t is None, "Suspected event has point estimate")

    else:
        require(t is None and start is None and end is None,
                "Abstention contains collision times")
        require(visible is not True, "Contradictory visibility")

    return obj


def infer(images):
    prompt = build_prompt(images)

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "images": [x["base64"] for x in images],
        "stream": True,
        "format": "json",
        "think": False,
        "keep_alive": 0,
        "options": OPTIONS,
    }

    req = request.Request(
        API,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    started = time.perf_counter()
    chunks = []
    metadata = {}
    first_token = None
    error = None

    try:
        with request.urlopen(req, timeout=300) as response:
            for line in response:
                if not line.strip():
                    continue

                item = json.loads(line)

                if item.get("error"):
                    raise RuntimeError(item["error"])

                token = item.get("response", "")

                if token:
                    if first_token is None:
                        first_token = time.perf_counter() - started

                    chunks.append(token)
                    print(token, end="", flush=True)

                if item.get("done"):
                    metadata = item

        require(metadata.get("done") is True, "Incomplete API response")
        require(metadata.get("done_reason") != "length", "Truncated response")
        require(bool(chunks), "Empty response")

    except Exception as exc:
        error = repr(exc)

    elapsed = time.perf_counter() - started
    raw = "".join(chunks)
    parsed = None
    validation_error = None

    if error is None:
        try:
            parsed = validate_response(
                raw,
                [x["timestamp_sec"] for x in images]
            )
        except Exception as exc:
            validation_error = repr(exc)

    return {
        "prompt": prompt,
        "raw_response": raw,
        "parsed_response": parsed,
        "api_error": error,
        "validation_error": validation_error,
        "metadata": metadata,
        "first_token_sec": first_token,
        "inference_elapsed_sec": elapsed,
        "status": "PASS" if parsed is not None else "FAIL",
    }


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")

    parser.add_argument("--samples", nargs="+")
    args = parser.parse_args()

    manifest, candidates = load_inputs()

    ids = args.samples or sorted(manifest)

    require(len(ids) == len(set(ids)), "Duplicate requested samples")
    require(all(sid in manifest for sid in ids), "Unknown sample")

    if args.run:
        run_dir = OUTPUT / str(time.time_ns())
        run_dir.mkdir(parents=True, exist_ok=False)

    print("=== EXP-07 FRAME SAMPLING COMPARISON ===")
    print("Mode:", "DRY RUN" if args.dry_run else "INFERENCE")
    print("Samples:", len(ids))
    print("Frame budget:", FRAME_BUDGET)
    print("Human references loaded: NO")

    passed = 0
    failed = 0

    for sid in ids:
        row = manifest[sid]
        pred = candidates[sid]

        fps = float(row["fps"])
        count = int(row["decoded_frames"])
        path = DATA / row["filename"]

        plans = {
            "EXP-07A": uniform_indices(count),
            "EXP-07B": candidate_indices(pred),
        }

        for experiment_id, indices in plans.items():
            require(len(indices) == FRAME_BUDGET, "Frame budget mismatch")
            require(len(set(indices)) == FRAME_BUDGET, "Duplicate frames")
            require(all(0 <= i < count for i in indices), "Frame out of range")

            print(f"\n[{sid} / {experiment_id}]")
            print("Indices:", indices)
            print("Times:", [round(i / fps, 6) for i in indices])

            if args.dry_run:
                passed += 1
                continue

            started = time.perf_counter()

            result = {
                "experiment_id": experiment_id,
                "sample_id": sid,
                "video_id": row["video_id"],
                "group_id": row["group_id"],
                "split": row["split"],
                "viewpoint": row["viewpoint"],
                "model": MODEL,
                "options": OPTIONS,
                "frame_indices": indices,
                "image_resolution": [640, 360],
                "frame_budget": FRAME_BUDGET,
                "candidate_source_sha256": sha256(CANDIDATE_FILE),
                "video_sha256": sha256(path),
                "cached_candidate_elapsed_sec": (
                    pred["elapsed_sec"] if experiment_id == "EXP-07B" else 0
                ),
                "uses_human_references": False,
            }

            try:
                images = extract_frames(path, indices, fps, count)
                result["timestamps"] = [
                    x["timestamp_sec"] for x in images
                ]
                result.update(infer(images))

            except Exception as exc:
                result.update({
                    "status": "FAIL",
                    "pipeline_error": repr(exc),
                    "parsed_response": None,
                })

            result["pipeline_elapsed_sec"] = time.perf_counter() - started

            output = run_dir / f"{sid}_{experiment_id}.json"

            output.write_text(
                json.dumps(
                    result, ensure_ascii=False,
                    indent=2, allow_nan=False
                ),
                encoding="utf-8"
            )

            print("\nStatus:", result["status"])
            print("Saved:", output)

            if result["status"] == "PASS":
                passed += 1
            else:
                failed += 1

    print("\n=== FINAL RESULT ===")
    print("Passed:", passed)
    print("Failed:", failed)
    print("Status:", "PASS" if failed == 0 else "FAIL")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
