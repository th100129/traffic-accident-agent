"""Analyze A/B annotation coverage by video viewpoint."""

import argparse
import csv
import json
import os
import zipfile

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]


def main():
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path,
                        default=os.getenv("DATASET_ROOT"))
    parser.add_argument("--curated-root", type=Path,
                        default=os.getenv("CURATED_ROOT"))
    parser.add_argument("--output", type=Path,
                        default=ROOT.parent / "data"
                        / "visual_qa_pilot" / "bbox_analysis")
    args = parser.parse_args()

    if args.dataset_root is None or args.curated_root is None:
        raise RuntimeError("Set DATASET_ROOT and CURATED_ROOT")

    raw = args.dataset_root.resolve()
    curated = args.curated_root.resolve()
    output = args.output.resolve()

    if output == ROOT or ROOT in output.parents:
        raise ValueError("Output must be outside repository")

    def read_csv(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    videos = read_csv(curated / "train_manifest.csv")
    bbox_rows = read_csv(curated / "train_bbox_manifest.csv")

    if len(videos) != 659 or len(bbox_rows) != 82158:
        raise ValueError("Unexpected manifest version or size")

    records = {}
    seen_frames = set()

    with ExitStack() as stack:
        archives = {}

        def read_json(zip_path, member):
            path = raw / zip_path
            if path not in archives:
                archives[path] = stack.enter_context(
                    zipfile.ZipFile(path)
                )
            return json.loads(archives[path].read(member))

        print("=== VIDEO VIEWPOINT ANALYSIS ===", flush=True)

        for row in videos:
            vid = row["video_id"]

            if vid in records:
                raise ValueError("Duplicate video ID")

            label = read_json(
                row["label_zip_path"], row["label_file"]
            )

            if label["video"]["video_name"] != vid:
                raise ValueError("Video label ID mismatch")

            records[vid] = {
                "video_id": vid,
                "viewpoint": str(label["video"]["video_point_of_view"]),
                "category": row["category"],
                "annotated_frames": 0,
                "a_frames": 0,
                "b_frames": 0,
                "both_frames": 0
            }

        print("Videos loaded:", len(records))
        print("=== CURATED BBOX ANALYSIS ===", flush=True)

        for i, row in enumerate(bbox_rows, 1):
            vid = row["video_id"]

            if row["final_split"] != "train":
                raise ValueError("Unexpected split")

            if vid not in records:
                raise ValueError("Unknown video ID")

            if (
                row["bbox_qa_eligible"] != "1"
                or row["status"] != "PASS"
                or int(row["error_objects"]) != 0
                or int(row["review_objects"]) != 0
            ):
                raise ValueError("Ineligible BBox row")

            frame = int(row["frame_number"])
            key = (vid, frame)

            if key in seen_frames:
                raise ValueError("Duplicate frame")

            seen_frames.add(key)

            label = read_json(
                row["label_zip_path"], row["label_file"]
            )

            label_vid = Path(
                label["video_file_name"]
            ).stem

            if label_vid != vid:
                raise ValueError("Video ID mismatch")

            if int(label["sequence_frame_number"]) != frame:
                raise ValueError("Frame number mismatch")

            objects = label.get("objects", [])

            a = any(
                obj.get("isObjectA") is True
                for obj in objects
            )

            b = any(
                obj.get("isObjectB") is True
                for obj in objects
            )

            rec = records[vid]
            rec["annotated_frames"] += 1
            rec["a_frames"] += int(a)
            rec["b_frames"] += int(b)
            rec["both_frames"] += int(a and b)

            if i % 10000 == 0 or i == len(bbox_rows):
                print(
                    f"Progress: {i}/{len(bbox_rows)}",
                    flush=True
                )

    groups = defaultdict(list)

    for rec in records.values():
        groups[rec["viewpoint"]].append(rec)

    summary = []

    print("\n=== VIEWPOINT SUMMARY ===")

    for viewpoint, rows in sorted(groups.items()):
        n = len(rows)
        both = sum(r["both_frames"] > 0 for r in rows)
        annotated = sum(r["annotated_frames"] for r in rows)
        both_frames = sum(r["both_frames"] for r in rows)

        result = {
            "viewpoint": viewpoint,
            "videos": n,
            "videos_with_annotations": sum(
                r["annotated_frames"] > 0 for r in rows
            ),
            "videos_with_a": sum(
                r["a_frames"] > 0 for r in rows
            ),
            "videos_with_b": sum(
                r["b_frames"] > 0 for r in rows
            ),
            "videos_with_both": both,
            "video_pair_coverage_pct": round(100 * both / n, 4),
            "annotated_frames": annotated,
            "both_frames": both_frames,
            "frame_pair_coverage_pct": round(
                100 * both_frames / annotated, 4
            ) if annotated else None
        }

        summary.append(result)
        print(json.dumps(result, indent=2))

    output.mkdir(parents=True, exist_ok=True)

    with (output / "curated_viewpoint_per_video.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(next(iter(records.values())))
        )
        writer.writeheader()
        writer.writerows(records.values())

    with (output / "curated_viewpoint_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(summary[0])
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\n=== FINAL RESULT ===")
    print("Videos:", len(records))
    print("BBox rows:", len(seen_frames))
    print("Videos with both:",
          sum(r["both_frames"] > 0 for r in records.values()))
    print("Output:", output)
    print("Status: PASS")


if __name__ == "__main__":
    main()
