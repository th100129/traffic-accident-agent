"""EXP-09B: Evidence-first risk factor extraction."""

import base64
import hashlib
import json
from pathlib import Path

import experiment_risk_factor_vlm as a


EXPERIMENT = "EXP-09B"

BASELINE_RUN = (
    a.base.DATA
    / "vlm_experiments"
    / "EXP-09A"
    / "1797232204229859300"
)

EXPECTED_A_SHA = (
    "33220798cc2f768d237793966a050f70e"
    "6f398307c5288c356afc2948a7a5bb8"
)

ORIGINAL_PROMPT = a.build_prompt
ORIGINAL_EXTRACT = a.base.extract_frames

EXTRA_RULES = """
FINAL EVIDENCE-FIRST REVIEW:

Before returning JSON, silently review each proposed factor.

1. Return only the strongest directly observable risks.
Zero, one, or two factors are acceptable.
Three is a maximum, not a target.
Never add a factor merely to fill the array.

2. Separate visible facts from risk relevance.
Ordinary crossing, walking, turning, lane changes,
or stationary vehicles alone do not establish risk.
Require a specific visible conflict, hazardous
physical condition, or relevant visibility limitation.

3. Verify every claimed object, position, and relation
against the cited frames.
Do not assume a vehicle occupies the ego lane.
Do not infer obstruction merely because an object
appears in the image.

4. For motion claims, compare at least two frames.
Check that the cited frames actually support the
claimed movement and direction.
Do not describe standing or walking when the person
is visibly lying down or changing posture.

5. Do not cite a frame where the relevant observation
is absent or cannot be identified.
Every cited timestamp must contribute evidence.

6. Use simple, narrow descriptions.
Do not combine a verified observation with an
unverified explanation, cause, or consequence.
Remove unsupported details.

7. Do not predict future pedestrian actions.
Do not infer driver awareness or intentions.
Do not assume that camera visibility equals
the driver's actual visibility.

8. If no specific risk can be established because
the frames are insufficient, return undetermined.
If the visible scene is assessable but no specific
risk is observed, return not_observed.

9. Do not write numeric timestamps inside description,
evidence, or uncertainty.
Use evidence_times exclusively for timestamps.

10. Prefer omission over speculation.
Check the final JSON against these rules.
"""


def build_prompt(images):
    return ORIGINAL_PROMPT(images) + "\n" + EXTRA_RULES


def main():
    a.base.require(
        a.base.sha256(Path(a.__file__)) == EXPECTED_A_SHA,
        "EXP-09A source hash mismatch"
    )

    manifest, _ = a.base.load_inputs()

    baselines = {}

    print("===== EXP-09B BASELINE CHECK =====")

    for sid in a.SAMPLES:
        path = BASELINE_RUN / f"{sid}_EXP-09A.json"

        record = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        row = manifest[sid]

        assert record["experiment_id"] == "EXP-09A"
        assert record["sample_id"] == sid
        assert record["status"] == "PASS"
        assert record["split"] == "train"
        assert record["video_id"] == row["video_id"]
        assert record["group_id"] == row["group_id"]
        assert record["model"] == a.base.MODEL
        assert record["options"] == a.OPTIONS
        assert record["frame_budget"] == 5
        assert record["image_resolution"] == [640, 360]
        assert record["uses_human_references"] is False
        assert record["uses_accident_labels"] is False
        assert record["uses_candidate_guidance"] is False

        assert (
            record["experiment_source_sha256"]
            == EXPECTED_A_SHA
        )

        video_path = a.base.DATA / row["filename"]

        assert (
            a.base.sha256(video_path)
            == record["video_sha256"]
        )

        assert record["frame_indices"] == (
            a.base.uniform_indices(
                int(row["decoded_frames"])
            )
        )

        baselines[video_path.resolve()] = record

        print(sid, "Baseline: PASS")

    def checked_extract(path, indices, fps, count):
        record = baselines[Path(path).resolve()]

        assert indices == record["frame_indices"]

        images = ORIGINAL_EXTRACT(
            path, indices, fps, count
        )

        times = [
            x["timestamp_sec"] for x in images
        ]

        hashes = [
            hashlib.sha256(
                base64.b64decode(x["base64"])
            ).hexdigest()
            for x in images
        ]

        assert times == record["timestamps"]
        assert hashes == record["jpeg_sha256"]

        old_prompt_hash = hashlib.sha256(
            ORIGINAL_PROMPT(images).encode("utf-8")
        ).hexdigest()

        assert (
            old_prompt_hash
            == record["prompt_sha256"]
        )

        print(
            record["sample_id"],
            "JPEG hashes: 5/5 MATCH"
        )

        return images

    original_experiment = a.EXPERIMENT
    original_output = a.OUTPUT

    try:
        a.EXPERIMENT = EXPERIMENT

        a.OUTPUT = (
            a.base.DATA
            / "vlm_experiments"
            / EXPERIMENT
        )

        a.build_prompt = build_prompt
        a.base.extract_frames = checked_extract

        print("===== EXP-09B CONFIGURATION =====")
        print("Prompt changed: YES")
        print("Validator changed: NO")
        print("Model options changed: NO")
        print("Sampling changed: NO")
        print("Human references loaded: NO")
        print("Development diagnostic: YES")
        print(
            "Wrapper SHA256:",
            a.base.sha256(Path(__file__))
        )

        a.main()

    finally:
        a.EXPERIMENT = original_experiment
        a.OUTPUT = original_output
        a.build_prompt = ORIGINAL_PROMPT
        a.base.extract_frames = ORIGINAL_EXTRACT

        assert (
            a.base.sha256(Path(a.__file__))
            == EXPECTED_A_SHA
        )


if __name__ == "__main__":
    main()
