"""Read video-level QA JSONL and flatten valid QA pairs."""

import json
from dataclasses import dataclass
from pathlib import Path


VIDEO_CATEGORIES = {
    "accident_type",
    "accident_place",
    "road_environment",
    "vehicle_action",
    "pedestrian_action",
    "collision_time",
    "risk_factor",
    "accident_summary",
}


@dataclass(frozen=True)
class QASample:
    qa_id: str
    video_id: str
    group_id: str
    split: str
    video_path: str
    category: str
    question: str
    answer: str
    source: tuple[str, ...]
    input_type: str
    evidence: dict | None


def load_qa_samples(paths, split):
    """Read QA files and return individual valid QA samples."""

    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Invalid split: {split}")

    samples = []
    seen_ids = set()
    video_metadata = {}

    for path in map(Path, paths):
        with path.open(encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):

                if not line.strip():
                    continue

                location = f"{path}:{line_no}"
                row = json.loads(line)

                if row["split"] != split:
                    continue

                video_id = row["video_id"]
                metadata = (
                    row["group_id"],
                    row["video_path"],
                )

                if video_metadata.setdefault(
                    video_id, metadata
                ) != metadata:
                    raise ValueError(
                        f"{location}: inconsistent video metadata"
                    )

                for qa in row["qa_pairs"]:
                    qa_id = qa["qa_id"]

                    if qa_id in seen_ids:
                        raise ValueError(
                            f"{location}: duplicate QA ID {qa_id}"
                        )

                    seen_ids.add(qa_id)

                    if type(qa["is_valid"]) is not bool:
                        raise ValueError(
                            f"{qa_id}: is_valid must be boolean"
                        )

                    if not qa["is_valid"]:
                        continue


                    review_required = (
                        qa.get("dataset_origin") == "visual"
                        or qa["category"] in {
                            "collision_time",
                            "risk_factor",
                            "accident_summary",
                        }
                    )

                    if review_required and qa.get("loader_eligible") is not True:
                        continue

                    if qa.get("loader_eligible", True) is not True:
                        continue


                    answer = qa["answer"]
                    question = qa["question"]

                    if not isinstance(
                        answer, str
                    ) or not answer.strip():
                        raise ValueError(
                            f"{qa_id}: valid QA has no answer"
                        )

                    if not isinstance(
                        question, str
                    ) or not question.strip():
                        raise ValueError(
                            f"{qa_id}: empty question"
                        )

                    category = qa["category"]
                    input_type = qa.get("input_type")

                    if (
                        input_type is None
                        and category in VIDEO_CATEGORIES
                    ):
                        input_type = "video"

                    if input_type == "frame":
                        input_type = "image"

                    if input_type not in {"video", "image"}:
                        raise ValueError(
                            f"{qa_id}: unsupported input type"
                        )

                    evidence = qa.get("evidence")

                    if input_type == "image":
                        if not isinstance(
                            evidence, dict
                        ) or not all(
                            evidence.get(key)
                            for key in (
                                "image_zip_path",
                                "image_file",
                            )
                        ):
                            raise ValueError(
                                f"{qa_id}: missing image evidence"
                            )

                    samples.append(
                        QASample(
                            qa_id=qa_id,
                            video_id=video_id,
                            group_id=row["group_id"],
                            split=split,
                            video_path=row["video_path"],
                            category=category,
                            question=question,
                            answer=answer,
                            source=tuple(qa["source"]),
                            input_type=input_type,
                            evidence=evidence,
                        )
                    )

    return samples
