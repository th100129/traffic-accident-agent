import csv
import json
from pathlib import Path

from experiment_accident_summary_vlm import (
    sanitize_label_context,
)

# Conservative, lossy mappings derived from the
# team's existing Label QA code.
# Unmapped and ambiguous codes are omitted.

PLACE_MAP = {
    7: "crosswalk",
    8: "crosswalk",
    9: "road",
}

ROAD_MAP = {
    28: "intersection",
    29: "intersection",
    30: "roadway",
    31: "roadway",
    32: "roadway",
}

PEDESTRIAN_MAP = {
    62: "crossing",
    63: "crossing",
    64: "crossing",
    65: "crossing",
    66: "crossing",
    67: "crossing",
    68: "crossing",
    69: "crossing",
    70: "crossing",
    71: "crossing",
    72: "crossing",
    73: "crossing",
    74: "walking",
    75: "walking",
    76: "walking",
    77: "walking",
    79: "walking",
    80: "walking",
    81: "walking",
    82: "crossing",
    83: "crossing",
    84: "crossing",
    85: "crossing",
    86: "crossing",
}

VEHICLE_MAP = {
    24: "moving forward",
    52: "moving forward",
    53: "moving forward",
    54: "turning left",
    55: "turning left",
    56: "turning left",
    72: "moving forward",
    73: "turning right",
    74: "moving forward",
    75: "turning right",
    76: "turning right",
    83: "reversing",
}

FIELD_MAPS = {
    "accident_place": (
        "accident_place",
        PLACE_MAP,
    ),
    "road_environment": (
        "accident_place_feature",
        ROAD_MAP,
    ),
    "pedestrian_action": (
        "vehicle_a_progress_info",
        PEDESTRIAN_MAP,
    ),
    "vehicle_action": (
        "vehicle_b_progress_info",
        VEHICLE_MAP,
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def context_from_label(label):
    require(
        label["split"] == "train",
        "Research context is restricted to train"
    )

    flag = label["eligibility"]["factor_qa_eligible"]

    require(
        type(flag) is int and flag in (0, 1),
        "Invalid factor eligibility"
    )

    if flag == 0:
        return {}

    original = label["original_label"]
    context = {}

    for category, (field, mapping) in FIELD_MAPS.items():
        code = original.get(field)

        require(
            type(code) is int,
            "Invalid label code: " + field
        )

        if code in mapping:
            context[category] = mapping[code]

    return sanitize_label_context(context, True)


def load_train_contexts(data_dir):
    data_dir = Path(data_dir)

    with (data_dir / "master_manifest.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = [
            row for row in csv.DictReader(f)
            if row["retained"] == "1"
            and row["final_split"] == "train"
        ]

    manifest = {
        row["video_id"]: row
        for row in rows
    }

    require(
        len(rows) == len(manifest) == 659,
        "Unexpected train manifest size"
    )

    contexts = {}

    with (data_dir / "refined_labels.jsonl").open(
        encoding="utf-8-sig"
    ) as f:
        for line in f:
            if not line.strip():
                continue

            label = json.loads(line)

            if label["split"] != "train":
                continue

            vid = label["video_id"]

            require(
                vid in manifest,
                "Unknown train video ID"
            )

            require(
                vid not in contexts,
                "Duplicate train label ID"
            )

            row = manifest[vid]

            require(
                row["group_id"] == label["group_id"],
                "Group ID mismatch"
            )

            flag = label["eligibility"]["factor_qa_eligible"]

            require(
                flag == int(row["factor_qa_eligible"]),
                "Factor eligibility mismatch"
            )

            contexts[vid] = {
                "video_id": vid,
                "group_id": label["group_id"],
                "split": "train",
                "label_eligible": flag == 1,
                "context": context_from_label(label),
            }

    require(
        set(contexts) == set(manifest),
        "Train context coverage mismatch"
    )

    return contexts


def self_test():
    import copy

    sample = {
        "split": "train",
        "eligibility": {
            "factor_qa_eligible": 1,
        },
        "original_label": {
            "accident_place": 8,
            "accident_place_feature": 28,
            "vehicle_a_progress_info": 63,
            "vehicle_b_progress_info": 55,
            "original_type": 135,
            "original_fault_a": 70,
            "original_fault_b": 30,
        },
        "reference_label": {
            "pdf_type": 135,
        },
    }

    count = 0

    def check(name, condition):
        nonlocal count
        require(condition, "Failed: " + name)
        count += 1
        print("PASS:", name)

    check(
        "basic mapping",
        context_from_label(sample) == {
            "accident_place": "crosswalk",
            "road_environment": "intersection",
            "pedestrian_action": "crossing",
            "vehicle_action": "turning left",
        }
    )

    invalid = copy.deepcopy(sample)
    invalid["eligibility"]["factor_qa_eligible"] = 0

    check(
        "ineligible context omitted",
        context_from_label(invalid) == {}
    )

    for code in (84, 85, 86):
        ambiguous = copy.deepcopy(sample)
        ambiguous["original_label"][
            "vehicle_b_progress_info"
        ] = code

        check(
            "ambiguous vehicle code " + str(code),
            "vehicle_action" not in
            context_from_label(ambiguous)
        )

    distance = copy.deepcopy(sample)
    distance["original_label"][
        "vehicle_a_progress_info"
    ] = 76

    check(
        "distance removed",
        context_from_label(distance)[
            "pedestrian_action"
        ] == "walking"
    )

    causal = copy.deepcopy(sample)
    causal["original_label"][
        "vehicle_a_progress_info"
    ] = 75

    check(
        "cause removed",
        context_from_label(causal)[
            "pedestrian_action"
        ] == "walking"
    )

    ambiguous = copy.deepcopy(sample)
    ambiguous["original_label"][
        "vehicle_a_progress_info"
    ] = 78

    check(
        "ambiguous pedestrian action omitted",
        "pedestrian_action" not in
        context_from_label(ambiguous)
    )

    check(
        "fault and type omitted",
        set(context_from_label(sample))
        <= set(FIELD_MAPS)
    )

    for split in ("validation", "test"):
        forbidden = copy.deepcopy(sample)
        forbidden["split"] = split

        rejected = False

        try:
            context_from_label(forbidden)
        except ValueError:
            rejected = True

        check(
            split + " context rejected",
            rejected
        )

    print("SELF-TEST:", count, "/", 11)

    require(count == 11, "Self-test count mismatch")

    return count
