import base64
import hashlib
import json
from pathlib import Path

import experiment_collision_vlm as base
import experiment_accident_summary_vlm as summary
import accident_summary_label_context as labels

SAMPLE_IDS = (
    "extended_01",
    "extended_02",
    "extended_08",
    "extended_11",
    "extended_13",
    "extended_19",
)

EXPERIMENTS = ("EXP-10A", "EXP-10B")

MODEL = "qwen3.5:4b-q4_K_M"

OPTIONS = {
    "num_ctx": 8192,
    "num_predict": 512,
    "temperature": 0,
    "seed": 42,
}

EXPECTED_CONTEXTS = {
    "extended_01": {
        "accident_place": "crosswalk",
        "pedestrian_action": "crossing",
        "vehicle_action": "moving forward",
    },
    "extended_02": {
        "accident_place": "crosswalk",
        "pedestrian_action": "crossing",
        "vehicle_action": "moving forward",
    },
    "extended_08": {
        "pedestrian_action": "crossing",
        "vehicle_action": "moving forward",
    },
    "extended_11": {
        "accident_place": "crosswalk",
        "pedestrian_action": "crossing",
        "vehicle_action": "moving forward",
    },
    "extended_13": {
        "pedestrian_action": "crossing",
    },
    "extended_19": {
        "road_environment": "roadway",
        "pedestrian_action": "walking",
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return digest(Path(path).read_bytes())


def load_contexts(data_dir):
    original = dict(labels.PLACE_MAP)

    require(
        original.get(9) == "road",
        "Unexpected place mapping"
    )

    try:
        labels.PLACE_MAP.pop(9)
        contexts = labels.load_train_contexts(data_dir)
    finally:
        labels.PLACE_MAP.clear()
        labels.PLACE_MAP.update(original)

    return contexts


def prepare_samples(data_dir):
    manifest, _ = base.load_inputs()
    contexts = load_contexts(data_dir)

    groups = set()

    for sid in SAMPLE_IDS:
        row = manifest[sid]

        require(
            row["split"] == "train",
            "Non-train sample"
        )

        group = row["group_id"]

        require(
            group not in groups,
            "Duplicate group"
        )

        groups.add(group)

        entry = contexts[row["video_id"]]

        require(
            entry["group_id"] == group,
            "Group mismatch"
        )

        require(
            entry["label_eligible"] is True,
            "Unexpected sample eligibility"
        )

        require(
            entry["context"] == EXPECTED_CONTEXTS[sid],
            "Context differs from verified input"
        )

        path = Path(base.DATA) / row["filename"]

        require(
            path.is_file(),
            "Missing video: " + sid
        )

        count = int(row["decoded_frames"])
        fps = float(row["fps"])

        indices = base.uniform_indices(count)

        require(
            len(indices) == 5,
            "Unexpected frame count"
        )

        images = base.extract_frames(
            path,
            indices,
            fps,
            count,
        )

        require(
            len(images) == 5,
            "Extracted frame count mismatch"
        )

        times = [
            image["timestamp_sec"]
            for image in images
        ]

        summary.normalize_times(times)

        jpeg_hashes = []

        for image in images:
            raw = base64.b64decode(
                image["base64"],
                validate=True,
            )

            require(
                raw.startswith(b"\xff\xd8")
                and raw.endswith(b"\xff\xd9"),
                "Invalid JPEG"
            )

            jpeg_hashes.append(digest(raw))

        yield {
            "sample_id": sid,
            "video_id": row["video_id"],
            "group_id": group,
            "split": row["split"],
            "viewpoint": row["viewpoint"],
            "video_sha256": file_sha(path),
            "frame_indices": list(indices),
            "timestamps": times,
            "jpeg_sha256": jpeg_hashes,
            "images": images,
            "context": dict(entry["context"]),
            "label_eligible": True,
        }


def prompt_for(sample, experiment_id):
    require(
        experiment_id in EXPERIMENTS,
        "Unknown experiment"
    )

    if experiment_id == "EXP-10A":
        return summary.build_prompt(
            sample["timestamps"],
            experiment_id,
        )

    return summary.build_prompt(
        sample["timestamps"],
        experiment_id,
        sample["context"],
        sample["label_eligible"],
    )


def infer_sample(sample, experiment_id):
    prompt = prompt_for(sample, experiment_id)

    original_prompt = base.build_prompt
    original_validator = base.validate_response
    original_options = base.OPTIONS

    def build_prompt(images):
        times = [
            image["timestamp_sec"]
            for image in images
        ]

        require(
            times == sample["timestamps"],
            "Inference timestamp mismatch"
        )

        hashes = [
            digest(base64.b64decode(image["base64"]))
            for image in images
        ]

        require(
            hashes == sample["jpeg_sha256"],
            "Inference image mismatch"
        )

        return prompt

    try:
        base.build_prompt = build_prompt
        base.validate_response = summary.validate_response
        base.OPTIONS = dict(OPTIONS)

        result = base.infer(sample["images"])

    finally:
        base.build_prompt = original_prompt
        base.validate_response = original_validator
        base.OPTIONS = original_options

    return result


class MockResponse:
    def __init__(self, response):
        self.response = response

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.response)

    def readline(self):
        if not hasattr(self, "_iterator"):
            self._iterator = iter(self.response)

        return next(self._iterator, b"")

    def read(self):
        return b"".join(self.response)


def dry_run(data_dir):
    import socket

    original_urlopen = base.request.urlopen
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    original_prompt = base.build_prompt
    original_validator = base.validate_response
    original_options = base.OPTIONS

    request_count = 0
    checks = 0
    sample_count = 0

    def deny_network(*args, **kwargs):
        raise RuntimeError(
            "Network disabled during dry-run"
        )

    def fake_urlopen(req, *args, **kwargs):
        nonlocal request_count

        request_count += 1

        require(
            req.full_url.endswith("/api/generate"),
            "Unexpected API endpoint"
        )

        payload = json.loads(
            req.data.decode("utf-8")
        )

        require(
            payload["model"] == MODEL,
            "Unexpected model"
        )

        require(
            payload["prompt"] == expected_prompt,
            "Prompt payload mismatch"
        )

        require(
            payload["options"] == OPTIONS,
            "Options payload mismatch"
        )

        require(
            payload.get("stream") is True,
            "Unexpected streaming configuration"
        )

        require(
            payload.get("format") == "json",
            "Unexpected output format"
        )

        require(
            payload.get("think") is False,
            "Unexpected thinking configuration"
        )

        hashes = [
            digest(base64.b64decode(image))
            for image in payload["images"]
        ]

        require(
            hashes == sample["jpeg_sha256"],
            "API image payload mismatch"
        )

        # Synthetic fixture only.
        # Not a claim about the actual video.
        fixture = {
            "summary_status": "undetermined",
            "before": None,
            "during": None,
            "after": None,
            "uncertainty": "Synthetic dry-run fixture.",
        }

        chunks = [
            {
                "response": json.dumps(fixture),
                "done": False,
            },
            {
                "response": "",
                "done": True,
                "done_reason": "stop",
                "total_duration": 1,
                "load_duration": 0,
                "prompt_eval_count": 1,
                "prompt_eval_duration": 1,
                "eval_count": 1,
                "eval_duration": 1,
            },
        ]

        return MockResponse([
            (json.dumps(chunk) + "\n").encode("utf-8")
            for chunk in chunks
        ])

    try:
        socket.socket.connect = deny_network
        socket.socket.connect_ex = deny_network
        base.request.urlopen = fake_urlopen

        for sample in prepare_samples(data_dir):
            sample_count += 1

            print("\n===== SAMPLE =====")

            print(json.dumps({
                key: value
                for key, value in sample.items()
                if key != "images"
            }, ensure_ascii=False, indent=2))

            for experiment_id in EXPERIMENTS:
                expected_prompt = prompt_for(
                    sample,
                    experiment_id,
                )

                if experiment_id == "EXP-10A":
                    require(
                        "Optional label context:"
                        not in expected_prompt,
                        "Video-only label leakage"
                    )

                else:
                    context_text = expected_prompt.split(
                        "Optional label context: ", 1
                    )[1].splitlines()[0]

                    require(
                        json.loads(context_text)
                        == sample["context"],
                        "Label context mismatch"
                    )

                previous_requests = request_count

                result = infer_sample(
                    sample,
                    experiment_id,
                )

                require(
                    request_count == previous_requests + 1,
                    "Unexpected request count"
                )

                require(
                    result["status"] == "PASS",
                    "Mock inference failed: "
                    + str(result.get("api_error"))
                    + " / "
                    + str(result.get("validation_error"))
                )

                require(
                    not result.get("api_error"),
                    "Unexpected API error"
                )

                require(
                    not result.get("validation_error"),
                    "Unexpected validation error"
                )

                require(
                    result["parsed_response"][
                        "summary_status"
                    ] == "undetermined",
                    "Mock response mismatch"
                )

                require(
                    base.build_prompt is original_prompt
                    and base.validate_response
                    is original_validator
                    and base.OPTIONS is original_options,
                    "Base functions not restored"
                )

                checks += 1

                print(json.dumps({
                    "experiment_id": experiment_id,
                    "sample_id": sample["sample_id"],
                    "prompt_sha256": digest(
                        expected_prompt.encode("utf-8")
                    ),
                    "mock_api": "PASS",
                    "validator": "PASS",
                    "synthetic_fixture": True,
                    "eligible_for_training": False,
                    "eligible_for_final_evaluation": False,
                }, indent=2))

    finally:
        base.request.urlopen = original_urlopen
        socket.socket.connect = original_connect
        socket.socket.connect_ex = original_connect_ex

    require(sample_count == 6, "Sample count mismatch")
    require(checks == 12, "Mock check count mismatch")
    require(request_count == 12, "Request count mismatch")

    print("\n===== DRY-RUN SUMMARY =====")
    print("Samples:", sample_count)
    print("Extracted frames:", sample_count * 5)
    print("Mock API requests:", request_count)
    print("Mock validation:", checks, "/ 12")
    print("Real model inference: NO")

    return checks


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if not args.dry_run:
        parser.error("Only dry-run is enabled.")

    dry_run(args.data_dir)
