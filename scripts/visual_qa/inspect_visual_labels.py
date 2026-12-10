"""Inspect video and frame annotations for visual QA experiments."""

import os
import json
import zipfile
from pathlib import Path
from collections import Counter

import pandas as pd
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]


def main():
    load_dotenv(ROOT / ".env")

    root = Path(os.environ["DATASET_ROOT"])
    train = pd.read_csv(os.environ["TRAIN_DATA_PATH"])

    pilot = ROOT.parent / "data" / "visual_qa_pilot"
    samples = pd.read_csv(pilot / "pilot_samples.csv")

    image_zips = [
        p for p in root.rglob("*.zip")
        if p.name.startswith(("TL_", "VL_"))
        and "_\uc774\ubbf8\uc9c0_" in p.name
    ]

    summary = []

    print("=== VISUAL LABEL INSPECTION ===")
    print("Image label archives:", len(image_zips))

    for _, sample in samples.iterrows():

        vid = sample["video_id"]
        sid = sample["sample_id"]

        row = train[train["video_id"] == vid].iloc[0]
        path = root / row["label_zip_path"]

        print("\n" + "=" * 55)
        print("Sample:", sid)
        print("Video ID:", vid)

        with zipfile.ZipFile(path) as z:
            matches = [
                n for n in z.namelist()
                if Path(n).name == Path(row["label_file"]).name
            ]

            if len(matches) != 1:
                raise ValueError(f"Invalid label match: {vid}")

            label = json.loads(z.read(matches[0]))

        video = label.get("video", {})

        populated = [
            k for k, v in video.items()
            if v is not None and v != ""
        ]

        empty = [
            k for k, v in video.items()
            if v is None or v == ""
        ]

        time_candidates = [
            k for k in video
            if any(
                word in k.lower()
                for word in ("time", "frame", "timestamp")
            )
        ]

        print("Populated fields:", populated)
        print("Empty fields:", empty)
        print("Time field candidates:", time_candidates)

        frames = {}
        categories = Counter()
        duplicate_frames = 0
        conflicting_frames = set()

        for archive in image_zips:

            with zipfile.ZipFile(archive) as z:

                members = [
                    n for n in z.namelist()
                    if vid in Path(n).parts
                    and n.lower().endswith(".json")
                ]

                for name in members:

                    data = json.loads(z.read(name))

                    if data.get("video_file_name") != vid:
                        continue

                    number = data.get("sequence_frame_number")

                    if not isinstance(number, int):
                        continue

                    objects = data.get("objects", [])

                    if number in frames:
                        duplicate_frames += 1

                        if frames[number] != objects:
                            conflicting_frames.add(number)

                        continue

                    frames[number] = objects

        for number in conflicting_frames:
            frames.pop(number, None)

        a_frames = 0
        b_frames = 0
        both_frames = 0

        for objects in frames.values():

            has_a = any(
                obj.get("isObjectA") is True
                for obj in objects
            )

            has_b = any(
                obj.get("isObjectB") is True
                for obj in objects
            )

            a_frames += int(has_a)
            b_frames += int(has_b)
            both_frames += int(has_a and has_b)

            categories.update(
                obj.get("category", "unknown")
                for obj in objects
            )

        total = int(sample["frame_count"])

        coverage = round(len(frames) / total * 100, 2)

        print("Video frames:", total)
        print("Annotated frames:", len(frames))
        print("Duplicate frames:", duplicate_frames)
        print("Conflicting frames:", len(conflicting_frames))
        print("Annotation coverage:", coverage)
        print("Object A frames:", a_frames)
        print("Object B frames:", b_frames)
        print("Both A/B frames:", both_frames)
        print("Object categories:", dict(categories))

        summary.append({
            "sample_id": sid,
            "video_id": vid,
            "video_frames": total,
            "annotated_frames": len(frames),
            "duplicate_frames": duplicate_frames,
            "conflicting_frames": len(conflicting_frames),
            "coverage_percent": coverage,
            "object_a_frames": a_frames,
            "object_b_frames": b_frames,
            "both_ab_frames": both_frames,
            "time_field_candidates": ";".join(time_candidates)
        })

    output = pilot / "label_inspection_summary.csv"

    pd.DataFrame(summary).to_csv(
        output,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== FINAL RESULT ===")
    print("Inspected samples:", len(summary))
    print("Output:", output)


if __name__ == "__main__":
    main()
