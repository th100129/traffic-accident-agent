"""Select a stratified, group-disjoint Train-only extension set."""

import csv
import json
import os
import random
import shutil
import tempfile
import zipfile

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import cv2
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]

load_dotenv(ROOT / ".env")

RAW = Path(os.environ["DATASET_ROOT"])
CURATED = Path(os.environ["CURATED_ROOT"])

DATA = ROOT.parent / "data"
PILOT = DATA / "visual_qa_pilot"
OUTPUT = DATA / "visual_qa_extended"

SEED = 42
PER_STRATUM = 2


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(
            "Output already exists. Refusing overwrite."
        )

    train = read_csv(
        CURATED / "train_manifest.csv"
    )

    pilot = read_csv(
        PILOT / "pilot_samples.csv"
    )

    if len(train) != 659:
        raise ValueError("Unexpected Train size")

    if len(pilot) != 5:
        raise ValueError("Unexpected pilot size")

    train_ids = {
        row["video_id"] for row in train
    }

    if len(train_ids) != len(train):
        raise ValueError("Duplicate Train video ID")

    pilot_ids = {
        row["video_id"] for row in pilot
    }

    if not pilot_ids <= train_ids:
        raise ValueError("Pilot is not Train-only")

    excluded_groups = {
        row["group_id"]
        for row in train
        if row["video_id"] in pilot_ids
    }

    groups = defaultdict(list)

    with ExitStack() as stack:
        archives = {}

        for row in train:
            if row["final_split"] != "train":
                raise ValueError("Unexpected split")

            if row["video_id"] in pilot_ids:
                continue

            if row["group_id"] in excluded_groups:
                continue

            if row["scene_qa_eligible"] != "1":
                continue

            archive_path = RAW / row["label_zip_path"]

            if archive_path not in archives:
                archives[archive_path] = (
                    stack.enter_context(
                        zipfile.ZipFile(archive_path)
                    )
                )

            label = json.loads(
                archives[archive_path].read(
                    row["label_file"]
                )
            )

            video = label["video"]

            if video["video_name"] != row["video_id"]:
                raise ValueError("Video ID mismatch")

            viewpoint = str(
                video["video_point_of_view"]
            )

            if viewpoint not in {"1", "3"}:
                continue

            item = dict(row)
            item["viewpoint"] = viewpoint

            key = (
                row["category"],
                viewpoint
            )

            groups[key].append(item)

    if len(groups) != 10:
        raise ValueError(
            f"Expected 10 strata, found {len(groups)}"
        )

    rng = random.Random(SEED)

    selected = []
    used_groups = set(excluded_groups)

    print("=== STRATIFIED SAMPLE SELECTION ===")

    for key in sorted(groups):
        pool = sorted(
            groups[key],
            key=lambda r: r["video_id"]
        )

        rng.shuffle(pool)

        chosen = []

        for row in pool:
            gid = row["group_id"]

            if gid in used_groups:
                continue

            chosen.append(row)
            used_groups.add(gid)

            if len(chosen) == PER_STRATUM:
                break

        if len(chosen) != PER_STRATUM:
            raise RuntimeError(
                f"Insufficient unique groups: {key}"
            )

        selected.extend(chosen)

        print(
            key,
            "Available:", len(pool),
            "Selected:", len(chosen)
        )

    if len(selected) != 20:
        raise RuntimeError("Expected 20 samples")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    temporary = Path(
        tempfile.mkdtemp(
            prefix="visual_qa_extended_tmp_",
            dir=OUTPUT.parent
        )
    )

    manifest = []

    try:
        with ExitStack() as stack:
            archives = {}

            for i, row in enumerate(selected, 1):
                sid = f"extended_{i:02d}"
                destination = temporary / (sid + ".mp4")

                archive_path = (
                    RAW / row["source_zip_path"]
                )

                if archive_path not in archives:
                    archives[archive_path] = (
                        stack.enter_context(
                            zipfile.ZipFile(archive_path)
                        )
                    )

                with archives[archive_path].open(
                    row["source_file"]
                ) as src:
                    with destination.open("wb") as dst:
                        shutil.copyfileobj(src, dst)

                cap = cv2.VideoCapture(
                    str(destination)
                )

                try:
                    if not cap.isOpened():
                        raise RuntimeError(
                            "Video open failed"
                        )

                    fps = cap.get(cv2.CAP_PROP_FPS)
                    decoded = 0

                    while True:
                        ok, frame = cap.read()

                        if not ok:
                            break

                        decoded += 1

                    if decoded == 0 or fps <= 0:
                        raise RuntimeError(
                            "Video decode failed"
                        )

                finally:
                    cap.release()

                manifest.append({
                    "sample_id": sid,
                    "video_id": row["video_id"],
                    "group_id": row["group_id"],
                    "category": row["category"],
                    "viewpoint": row["viewpoint"],
                    "split": "train",
                    "fps": fps,
                    "decoded_frames": decoded,
                    "duration_sec": decoded / fps,
                    "filename": destination.name,
                    "seed": SEED
                })

                print(
                    sid,
                    row["video_id"],
                    f"viewpoint={row['viewpoint']}",
                    f"frames={decoded}",
                    "PASS",
                    flush=True
                )

        path = temporary / "extended_manifest.csv"

        with path.open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(manifest[0])
            )

            writer.writeheader()
            writer.writerows(manifest)

        if OUTPUT.exists():
            OUTPUT.rmdir()

        temporary.rename(OUTPUT)

    except Exception:
        shutil.rmtree(
            temporary, ignore_errors=True
        )
        raise

    print("\n=== FINAL RESULT ===")
    print("Selected videos:", len(manifest))
    print("Unique groups:", len({
        row["group_id"] for row in manifest
    }))
    print("Pilot overlap: 0")
    print("Split: train")
    print("Ground truth timestamps used: NO")
    print("Seed:", SEED)
    print("Saved:", OUTPUT)
    print("Status: PASS")


if __name__ == "__main__":
    main()
