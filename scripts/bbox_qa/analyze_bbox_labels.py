import os
import csv
import json
import zipfile

from pathlib import Path
from collections import Counter, defaultdict
from contextlib import ExitStack


DATA_DIR = Path(os.environ["DATA_DIR"])
RAW_DIR = Path(os.environ["RAW_DIR"])

MANIFEST = DATA_DIR / "train_bbox_manifest.csv"

category_counts = Counter()

object_a_categories = Counter()
object_b_categories = Counter()
object_others_categories = Counter()

frame_stats = Counter()
error_counts = Counter()

video_info = defaultdict(
    lambda: {
        "frames": 0,
        "a_categories": set(),
        "b_categories": set(),
        "both_frames": 0,
        "ambiguous_frames": 0,
    }
)

zip_cache = {}


with ExitStack() as stack:
    with MANIFEST.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row["bbox_qa_eligible"] != "1":
                continue

            if row["final_split"] != "train":
                continue

            if row["status"] != "PASS":
                continue

            frame_stats["eligible_frames"] += 1

            video_id = row["video_id"]
            zip_path = RAW_DIR / row["label_zip_path"]

            try:
                if zip_path not in zip_cache:
                    zip_cache[zip_path] = stack.enter_context(
                        zipfile.ZipFile(zip_path, "r")
                    )

                z = zip_cache[zip_path]

                with z.open(row["label_file"]) as jf:
                    data = json.loads(
                        jf.read().decode("utf-8-sig")
                    )

                objects = data["objects"]

                if len(objects) != int(row["objects"]):
                    raise ValueError("Object count mismatch")

                if not isinstance(objects, list):
                    raise ValueError("Invalid objects")

                if Path(data["video_file_name"]).stem != video_id:
                    raise ValueError("Video ID mismatch")

                if int(data["sequence_frame_number"]) != int(
                    row["frame_number"]
                ):
                    raise ValueError("Frame number mismatch")

                for obj in objects:
                    if not isinstance(obj["category"], str):
                        raise ValueError("Invalid category")

                    for key in (
                        "isObjectA",
                        "isObjectB",
                        "isObjectOthers",
                    ):
                        if not isinstance(obj[key], bool):
                            raise ValueError(f"Invalid flag: {key}")

            except Exception as e:
                frame_stats["read_errors"] += 1
                error_counts[str(e)] += 1
                continue

            frame_stats["processed_frames"] += 1

            info = video_info[video_id]
            info["frames"] += 1

            a_objects = []
            b_objects = []

            for obj in objects:

                category = obj["category"]

                category_counts[category] += 1

                if obj["isObjectA"]:
                    a_objects.append(obj)
                    object_a_categories[category] += 1
                    info["a_categories"].add(category)

                if obj["isObjectB"]:
                    b_objects.append(obj)
                    object_b_categories[category] += 1
                    info["b_categories"].add(category)

                if obj["isObjectOthers"]:
                    object_others_categories[category] += 1

            if a_objects:
                frame_stats["frames_with_a"] += 1

            if b_objects:
                frame_stats["frames_with_b"] += 1

            if a_objects and b_objects:
                frame_stats["frames_with_both"] += 1
                info["both_frames"] += 1

            if not a_objects and not b_objects:
                frame_stats["frames_without_a_b"] += 1

            ambiguous = (
                len(a_objects) > 1
                or len(b_objects) > 1
                or any(
                    obj["isObjectA"] and obj["isObjectB"]
                    for obj in objects
                )
            )

            if ambiguous:
                frame_stats["ambiguous_frames"] += 1
                info["ambiguous_frames"] += 1

            if (
                len(a_objects) == 1
                and len(b_objects) == 1
                and not ambiguous
            ):
                frame_stats["unique_a_b_frames"] += 1

            if frame_stats["processed_frames"] % 10000 == 0:
                print(
                    "Processed:",
                    frame_stats["processed_frames"]
                )


# Video-level statistics

video_stats = Counter()
role_pairs = Counter()

for video_id, info in video_info.items():

    video_stats["total_videos"] += 1

    if info["a_categories"]:
        video_stats["videos_with_a"] += 1

    if info["b_categories"]:
        video_stats["videos_with_b"] += 1

    if info["a_categories"] and info["b_categories"]:
        video_stats["videos_with_a_and_b"] += 1

    if info["both_frames"] > 0:
        video_stats["videos_with_both_same_frame"] += 1

    if info["ambiguous_frames"] > 0:
        video_stats["videos_with_ambiguous_frames"] += 1

    if (
        len(info["a_categories"]) == 1
        and len(info["b_categories"]) == 1
        and info["ambiguous_frames"] == 0
    ):
        video_stats["videos_with_consistent_roles"] += 1

        a = next(iter(info["a_categories"]))
        b = next(iter(info["b_categories"]))

        role_pairs[f"A={a}, B={b}"] += 1


def print_counter(title, counter):
    print(f"\n[{title}]")

    for key, value in counter.most_common():
        print(f"{key}: {value}")


print_counter("OBJECT CATEGORIES", category_counts)
print_counter("OBJECT A CATEGORIES", object_a_categories)
print_counter("OBJECT B CATEGORIES", object_b_categories)
print_counter("OBJECT OTHERS CATEGORIES", object_others_categories)
print_counter("FRAME STATISTICS", frame_stats)
print_counter("VIDEO STATISTICS", video_stats)
print_counter("A/B ROLE PAIRS", role_pairs)
print_counter("READ ERRORS", error_counts)


report = {
    "object_categories": dict(category_counts),
    "object_a_categories": dict(object_a_categories),
    "object_b_categories": dict(object_b_categories),
    "object_others_categories": dict(object_others_categories),
    "frame_statistics": dict(frame_stats),
    "video_statistics": dict(video_stats),
    "role_pairs": dict(role_pairs),
    "read_errors": dict(error_counts),
}

output_dir = Path("data/qa_draft")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "train_bbox_analysis.json"

with output_path.open("w", encoding="utf-8") as f:
    json.dump(
        report,
        f,
        ensure_ascii=False,
        indent=2
    )

print("\nSaved:", output_path)