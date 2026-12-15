"""Select reproducible pilot videos for visual QA experiments."""

import argparse
import os
import random
import zipfile
from pathlib import Path

import cv2
import pandas as pd
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]


def main():
    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = Path(os.environ["DATASET_ROOT"])
    train = pd.read_csv(os.environ["TRAIN_DATA_PATH"])

    output = args.output or (
        ROOT.parent / "data" / "visual_qa_pilot"
    )

    output = output.resolve()

    if output == ROOT or ROOT in output.parents:
        raise ValueError("Output must be outside the repository.")

    if output.exists() and any(output.iterdir()):
        print("Existing pilot data detected.")
        print("Output:", output)
        print("No existing files were modified.")
        return

    output.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    used_groups = set()
    records = []

    print("=== PILOT SAMPLE SELECTION ===")
    print("Seed:", args.seed)

    for category, group in train.groupby("category", sort=True):

        candidates = group[
            (group["retained"] == 1) &
            (group["final_split"] == "train") &
            (group["scene_qa_eligible"] == 1)
        ].sort_values("video_id").to_dict("records")

        rng.shuffle(candidates)

        for row in candidates:

            if row["group_id"] in used_groups:
                continue

            sid = f"sample_{len(records)+1:02d}"
            path = output / f"{sid}.mp4"

            try:
                archive = root / row["source_zip_path"]

                with zipfile.ZipFile(archive) as z:
                    members = [
                        n for n in z.namelist()
                        if not n.endswith("/")
                        and Path(n).name == row["source_file"]
                    ]

                    if len(members) != 1:
                        continue

                    path.write_bytes(z.read(members[0]))

                cap = cv2.VideoCapture(str(path))

                fps = cap.get(cv2.CAP_PROP_FPS)
                expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                decoded = 0

                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    decoded += 1

                cap.release()

                if (
                    fps <= 0 or decoded == 0
                    or expected <= 0 or decoded != expected
                ):
                    path.unlink(missing_ok=True)
                    print("Decode rejected:", sid)
                    continue

                records.append({
                    "sample_id": sid,
                    "video_id": row["video_id"],
                    "category": category,
                    "group_id": row["group_id"],
                    "split": "train",
                    "fps": fps,
                    "frame_count": decoded,
                    "duration_sec": round(decoded / fps, 3),
                    "video_path": str(path),
                    "collision_start_sec": None,
                    "collision_end_sec": None,
                    "manual_notes": ""
                })

                used_groups.add(row["group_id"])

                print(f"\n{sid}")
                print("Category:", category)
                print("Video ID:", row["video_id"])
                print("Group:", row["group_id"])
                print("FPS:", fps)
                print("Frames:", decoded)
                print("Decode: OK")

                break

            except Exception as e:
                path.unlink(missing_ok=True)
                print("Error:", str(e))

        if len(records) >= args.count:
            break

    pd.DataFrame(records).to_csv(
        output / "pilot_samples.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== FINAL RESULT ===")
    print("Selected videos:", len(records))
    print("Unique groups:", len(used_groups))
    print("Output:", output)
    print("Status:", "PASS" if len(records) == args.count else "REVIEW")


if __name__ == "__main__":
    main()
