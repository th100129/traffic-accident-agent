import json
import math
import re

EXPERIMENTS = {
    "EXP-10A": "video_only",
    "EXP-10B": "label_assisted",
}

PHASES = ("before", "during", "after")

TOP_KEYS = {
    "summary_status",
    "before",
    "during",
    "after",
    "uncertainty",
}

CLAIM_KEYS = {
    "description",
    "evidence_times",
}

MAX_CLAIMS_PER_PHASE = 2
MAX_DESCRIPTION_WORDS = 20
MAX_UNCERTAINTY_WORDS = 30

# Controlled vocabulary only.
# Raw label descriptions must not be passed directly.
# Mapping from actual dataset codes is handled separately.

SAFE_CONTEXT = {
    "accident_place": {
        "intersection",
        "road",
        "crosswalk",
        "parking area",
        "sidewalk",
    },
    "road_environment": {
        "marked crosswalk",
        "intersection",
        "roadway",
        "sidewalk",
    },
    "pedestrian_action": {
        "walking",
        "running",
        "standing",
        "crossing",
    },
    "vehicle_action": {
        "moving forward",
        "turning left",
        "turning right",
        "reversing",
        "stationary",
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sanitize_label_context(context, eligible):
    require(
        type(eligible) is bool,
        "Eligibility must be boolean"
    )

    require(
        isinstance(context, dict),
        "Context must be a dictionary"
    )

    if not eligible:
        return {}

    result = {}

    for key, allowed in SAFE_CONTEXT.items():
        value = context.get(key)

        if (
            isinstance(value, str)
            and value in allowed
        ):
            result[key] = value

    return result


def normalize_times(timestamps):
    require(
        isinstance(timestamps, (list, tuple)),
        "Invalid timestamp container"
    )

    require(
        len(timestamps) > 0,
        "No input timestamps"
    )

    values = []

    for value in timestamps:
        require(
            type(value) in (int, float),
            "Timestamp must be numeric"
        )

        require(
            math.isfinite(value) and value >= 0,
            "Invalid timestamp"
        )

        values.append(float(value))

    require(
        values == sorted(set(values)),
        "Input timestamps must be unique and sorted"
    )

    return values


def build_prompt(
    timestamps,
    experiment_id="EXP-10A",
    label_context=None,
    label_eligible=False,
):
    require(
        experiment_id in EXPERIMENTS,
        "Unknown experiment"
    )

    times = normalize_times(timestamps)

    if experiment_id == "EXP-10A":
        require(
            not label_context,
            "Video-only must not receive labels"
        )
        context = {}
    else:
        context = sanitize_label_context(
            label_context or {},
            label_eligible,
        )

    schema = {
        "summary_status": "partial",
        "before": [
            {
                "description": "One observable fact.",
                "evidence_times": [times[0]],
            }
        ],
        "during": None,
        "after": None,
        "uncertainty": None,
    }

    instructions = [
        "Summarize only visually supported facts.",
        "Images are chronological video frames.",
        "Do not assume that a collision occurred.",
        "Before means the period before a visible key event.",
        "During means a visible interaction or state change.",
        "After means an observable subsequent state.",
        "If phase assignment is unclear, use null.",
        "Do not force all three phases to be populated.",
        "Each claim must express one observable fact.",
        "Use at most two claims per phase.",
        "Use at most twenty words per claim.",
        "Attach actual input frame timestamps to every claim.",
        "Motion and state changes require multiple frames.",
        "Do not invent events between sampled frames.",
        "Do not infer continuous motion from sparse images.",
        "Do not infer contact from proximity alone.",
        "Falling does not prove physical contact.",
        "Camera shake does not prove collision.",
        "Do not infer intent, awareness, fault or violations.",
        "Do not infer injury, exact speed or physical distance.",
        "Do not infer unobserved braking or accident causes.",
        "Do not infer the identity of labeled road users.",
        "Avoid repeated claims across temporal phases.",
        "Maintain chronological order between phases.",
        "Use uncertainty for actual observation limitations.",
        "Uncertainty must not introduce speculative events.",
        "Use at most thirty words for uncertainty.",
        "Use null for unavailable phases.",
        "Complete means all three phases are populated.",
        "Partial means one or two phases are populated.",
        "Undetermined means all three phases are null.",
        "Return only one valid JSON object.",
        "Do not add timestamps inside description text.",
    ]

    prompt = "\n".join(instructions)

    prompt += (
        "\nInput timestamps: "
        + json.dumps(times)
    )

    if experiment_id == "EXP-10B":
        prompt += (
            "\nOptional label context: "
            + json.dumps(context, sort_keys=True)
            + "\nLabels are contextual hints, not visual evidence."
            + "\nIgnore labels not supported by the images."
            + "\nNever use labels to establish event timing."
            + "\nNever use labels to establish physical contact."
        )

    prompt += (
        "\nOutput structure example only: "
        + json.dumps(schema)
    )

    return prompt


def reject_duplicate_keys(pairs):
    result = {}

    for key, value in pairs:
        require(
            key not in result,
            "Duplicate JSON key: " + key
        )
        result[key] = value

    return result


def reject_constant(value):
    raise ValueError(
        "Non-finite JSON constant: " + value
    )


def check_text(value, max_words, field):
    require(
        isinstance(value, str),
        field + ": expected string"
    )

    require(
        bool(value.strip()),
        field + ": empty text"
    )

    require(
        len(value.split()) <= max_words,
        field + ": word limit exceeded"
    )

    require(
        len(value) <= max_words * 20,
        field + ": character limit exceeded"
    )


def resolve_time(value, timestamps):
    require(
        type(value) in (int, float),
        "Evidence timestamp must be numeric"
    )

    require(
        math.isfinite(value) and value >= 0,
        "Invalid evidence timestamp"
    )

    matches = [
        t for t in timestamps
        if (
            abs(value - t) <= 1e-6
            or abs(value - round(t, 2)) <= 1e-6
            or abs(value - round(t, 3)) <= 1e-6
        )
    ]

    require(
        len(matches) == 1,
        "Unknown or ambiguous evidence timestamp"
    )

    return matches[0]


def validate_response(raw_response, timestamps):
    times = normalize_times(timestamps)

    require(
        isinstance(raw_response, str),
        "Expected raw JSON string"
    )

    data = json.loads(
        raw_response,
        object_pairs_hook=reject_duplicate_keys,
        parse_constant=reject_constant,
    )

    require(
        isinstance(data, dict),
        "Expected JSON object"
    )

    require(
        set(data) == TOP_KEYS,
        "Unexpected top-level keys"
    )

    status = data["summary_status"]

    require(
        status in (
            "complete",
            "partial",
            "undetermined",
        ),
        "Invalid summary status"
    )

    populated = 0
    seen_claims = set()
    previous_phase_end = None

    for phase in PHASES:
        claims = data[phase]

        if claims is None:
            continue

        populated += 1

        require(
            isinstance(claims, list),
            phase + ": expected list or null"
        )

        require(
            1 <= len(claims) <= MAX_CLAIMS_PER_PHASE,
            phase + ": invalid claim count"
        )

        phase_times = []
        previous_claim_start = None

        for claim in claims:
            require(
                isinstance(claim, dict),
                "Expected claim object"
            )

            require(
                set(claim) == CLAIM_KEYS,
                "Unexpected claim keys"
            )

            description = claim["description"]

            check_text(
                description,
                MAX_DESCRIPTION_WORDS,
                phase,
            )

            # Reject explicit timestamp expressions.
            require(
                not re.search(
                    r"\b\d+(?:\.\d+)?\s*"
                    r"(?:s|sec|secs|second|seconds)\b",
                    description,
                    flags=re.IGNORECASE,
                ),
                "Timestamp inside description"
            )

            signature = re.sub(
                r"\W+",
                " ",
                description.casefold(),
            ).strip()

            require(
                signature not in seen_claims,
                "Duplicate claim"
            )

            seen_claims.add(signature)

            evidence = claim["evidence_times"]

            require(
                isinstance(evidence, list)
                and len(evidence) > 0,
                "Missing evidence timestamps"
            )

            canonical = [
                resolve_time(t, times)
                for t in evidence
            ]

            require(
                canonical == sorted(set(canonical)),
                "Evidence timestamps must be sorted and unique"
            )

            if previous_claim_start is not None:
                require(
                    canonical[0] >= previous_claim_start,
                    "Claim order is inconsistent"
                )

            previous_claim_start = canonical[0]

            claim["evidence_times"] = canonical
            phase_times.extend(canonical)

        phase_start = min(phase_times)
        phase_end = max(phase_times)

        if previous_phase_end is not None:
            require(
                phase_start >= previous_phase_end,
                "Temporal phases overlap or are reversed"
            )

        previous_phase_end = phase_end

    expected_status = (
        "complete" if populated == 3
        else "partial" if populated > 0
        else "undetermined"
    )

    require(
        status == expected_status,
        "Status and populated phases disagree"
    )

    uncertainty = data["uncertainty"]

    if uncertainty is not None:
        check_text(
            uncertainty,
            MAX_UNCERTAINTY_WORDS,
            "uncertainty",
        )

    return data


def self_test():
    import copy

    timestamps = [
        0.0,
        2.466667,
        4.933333,
        7.466667,
        9.933333,
    ]

    valid = {
        "summary_status": "complete",
        "before": [
            {
                "description": "A vehicle moves forward.",
                "evidence_times": [0.0, 2.47],
            }
        ],
        "during": [
            {
                "description": "A pedestrian changes posture.",
                "evidence_times": [4.933, 7.467],
            }
        ],
        "after": [
            {
                "description": "The pedestrian is on the road.",
                "evidence_times": [9.93],
            }
        ],
        "uncertainty": None,
    }

    passed = 0

    def accept(name, obj):
        nonlocal passed

        validate_response(
            json.dumps(obj),
            timestamps,
        )

        passed += 1
        print("PASS:", name)

    def reject(name, obj):
        nonlocal passed

        raw = (
            obj if isinstance(obj, str)
            else json.dumps(obj)
        )

        try:
            validate_response(raw, timestamps)
        except (ValueError, TypeError):
            passed += 1
            print("PASS:", name)
            return

        raise AssertionError(
            "Invalid response accepted: " + name
        )

    accept("complete", valid)

    partial = copy.deepcopy(valid)
    partial["summary_status"] = "partial"
    partial["after"] = None
    accept("partial", partial)

    unknown = {
        "summary_status": "undetermined",
        "before": None,
        "during": None,
        "after": None,
        "uncertainty": "The scene is obscured.",
    }

    accept("undetermined", unknown)

    invalid = copy.deepcopy(valid)
    invalid["summary_status"] = "partial"
    reject("status mismatch", invalid)

    invalid = copy.deepcopy(valid)
    invalid["extra"] = True
    reject("unexpected top-level key", invalid)

    invalid = copy.deepcopy(valid)
    del invalid["after"]
    reject("missing phase", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"] = []
    reject("empty phase", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"] *= 3
    reject("too many claims", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"][0]["description"] = " "
    reject("empty description", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"][0]["description"] = "word " * 21
    reject("description word limit", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"][0]["evidence_times"] = [1.0]
    reject("unknown timestamp", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"][0]["evidence_times"] = [True]
    reject("boolean timestamp", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"][0]["evidence_times"] = [float("nan")]
    reject("non-finite timestamp", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"][0]["evidence_times"] = []
    reject("missing evidence", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"][0]["evidence_times"] = [2.47, 0.0]
    reject("unsorted evidence", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"][0]["evidence_times"] = [2.47, 2.466667]
    reject("duplicate canonical timestamp", invalid)

    invalid = copy.deepcopy(valid)
    invalid["after"][0]["evidence_times"] = [0.0]
    reject("reversed temporal phases", invalid)

    invalid = copy.deepcopy(valid)
    invalid["during"][0]["evidence_times"] = [0.0, 4.933]
    reject("overlapping temporal phases", invalid)

    invalid = copy.deepcopy(valid)
    invalid["after"][0]["description"] = (
        invalid["before"][0]["description"]
    )
    reject("duplicate claim", invalid)

    invalid = copy.deepcopy(valid)
    invalid["before"][0]["description"] = "At 2.47s a car moves."
    reject("timestamp in description", invalid)

    invalid = copy.deepcopy(valid)
    invalid["uncertainty"] = ""
    reject("empty uncertainty", invalid)

    invalid = copy.deepcopy(valid)
    invalid["uncertainty"] = "word " * 31
    reject("uncertainty word limit", invalid)

    reject(
        "duplicate JSON key",
        '{"summary_status":"partial",'
        '"summary_status":"complete"}'
    )

    reject("malformed JSON", "{")
    reject("non-object JSON", "[]")

    context = {
        "accident_place": "intersection",
        "pedestrian_action": "walking",
        "vehicle_action": "unknown",
        "accident_type": "collision",
        "fault_ratio": "100",
    }

    sanitized = sanitize_label_context(context, True)

    assert sanitized == {
        "accident_place": "intersection",
        "pedestrian_action": "walking",
    }

    passed += 1
    print("PASS: label whitelist")

    assert sanitize_label_context(context, False) == {}

    passed += 1
    print("PASS: ineligible label exclusion")

    assert sanitize_label_context(
        {"pedestrian_action": "walking because of roadwork"},
        True,
    ) == {}

    passed += 1
    print("PASS: causal label exclusion")

    prompt_a = build_prompt(timestamps, "EXP-10A")

    assert "Optional label context:" not in prompt_a

    passed += 1
    print("PASS: video-only prompt")

    prompt_b = build_prompt(
        timestamps,
        "EXP-10B",
        context,
        True,
    )

    assert "Optional label context:" in prompt_b
    assert '"walking"' in prompt_b
    assert '"fault_ratio"' not in prompt_b
    assert '"accident_type"' not in prompt_b

    passed += 1
    print("PASS: label-assisted prompt")

    try:
        build_prompt(
            timestamps,
            "EXP-10A",
            context,
            True,
        )
    except ValueError:
        passed += 1
        print("PASS: video-only label injection rejected")
    else:
        raise AssertionError(
            "Video-only accepted label context"
        )

    print("SELF-TEST:", passed, "/", 31)
    assert passed == 31

    return passed


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
    else:
        parser.error(
            "Only --self-test is enabled at this stage."
        )
