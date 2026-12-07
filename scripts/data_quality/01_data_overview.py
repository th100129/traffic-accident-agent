import argparse
import csv
import json
import zipfile

from pathlib import Path
from collections import Counter

from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Hub 교통사고 데이터셋 구조 분석"
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None
    )

    return parser.parse_args()


def get_split(path):
    if "1.Training" in path.parts:
        return "train"

    if "2.Validation" in path.parts:
        return "validation"

    return "unknown"


def get_data_type(name):
    if "_영상_" in name:
        return "video"

    if "_이미지_" in name:
        return "image"

    return "unknown"


def get_role(name):
    prefix = name.split("_")[0]

    if prefix in ("TS", "VS"):
        return "source"

    if prefix in ("TL", "VL"):
        return "label"

    return "unknown"


def get_category(name):
    return Path(name).stem.split("_")[-1]


def main():
    args = parse_args()
    data_root = args.data_root.resolve()

    output_dir = (
        args.output_dir
        or data_root.parent / "data_quality_reports"
    )

    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    output_dir.mkdir(parents=True, exist_ok=True)

    zip_files = sorted(data_root.rglob("*.zip"))

    if not zip_files:
        raise RuntimeError("ZIP 파일을 찾을 수 없습니다.")

    results = []
    extension_counts = Counter()
    samples = {}

    print(f"\n데이터 경로: {data_root}")
    print(f"ZIP 파일 개수: {len(zip_files)}\n")

    for zip_path in tqdm(zip_files, desc="ZIP 구조 분석"):

        row = {
            "split": get_split(zip_path),
            "category": get_category(zip_path.name),
            "data_type": get_data_type(zip_path.name),
            "role": get_role(zip_path.name),
            "zip_name": zip_path.name,
            "zip_size_bytes": zip_path.stat().st_size,
            "file_count": 0,
            "uncompressed_bytes": 0,
            "extensions": "",
            "sample_file": "",
            "status": "OK",
            "error": ""
        }

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:

                members = [
                    info for info in zf.infolist()
                    if not info.is_dir()
                ]

                counts = Counter(
                    Path(info.filename).suffix.lower()
                    for info in members
                )

                extension_counts.update(counts)

                row["file_count"] = len(members)

                row["uncompressed_bytes"] = sum(
                    info.file_size for info in members
                )

                row["extensions"] = json.dumps(
                    dict(counts),
                    ensure_ascii=False
                )

                if not members:
                    row["status"] = "EMPTY"

                else:
                    row["sample_file"] = members[0].filename

                # Training 영상/이미지 라벨 JSON 예시 추출
                sample_key = row["data_type"]

                if (
                    row["split"] == "train"
                    and row["role"] == "label"
                    and sample_key not in samples
                ):
                    json_members = [
                        info for info in members
                        if info.filename.lower().endswith(".json")
                    ]

                    if json_members:
                        try:
                            info = json_members[0]

                            with zf.open(info) as f:
                                data = json.load(f)

                            samples[sample_key] = {
                                "zip_name": zip_path.name,
                                "json_name": info.filename,
                                "data": data
                            }

                        except Exception as e:
                            row["status"] = "SAMPLE_JSON_ERROR"
                            row["error"] = str(e)

        except Exception as e:
            row["status"] = "ERROR"
            row["error"] = str(e)

        results.append(row)

    # ZIP별 분석 결과 CSV 저장
    csv_path = output_dir / "data_overview.csv"

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    # 샘플 JSON 저장
    for data_type, sample in samples.items():

        sample_path = (
            output_dir / f"sample_{data_type}_label.json"
        )

        with sample_path.open(
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                sample["data"],
                f,
                ensure_ascii=False,
                indent=2
            )

    # 데이터 유형별 통계
    summary = Counter()

    for row in results:
        key = (
            row["split"],
            row["role"],
            row["data_type"]
        )

        summary[key] += row["file_count"]

    print("\n" + "=" * 65)
    print("데이터셋 분석 결과")
    print("=" * 65)

    for key, count in sorted(summary.items()):
        split, role, data_type = key

        print(
            f"{split:12} | "
            f"{role:8} | "
            f"{data_type:8} | "
            f"{count:,}개"
        )

    print("\n[파일 확장자별 개수]")

    for ext, count in extension_counts.most_common():
        print(f"{ext or '(없음)':10}: {count:,}개")

    total_files = sum(
        row["file_count"] for row in results
    )

    compressed_size = sum(
        row["zip_size_bytes"] for row in results
    )

    uncompressed_size = sum(
        row["uncompressed_bytes"] for row in results
    )

    error_count = sum(
        row["status"] != "OK" for row in results
    )

    print("\n[전체 통계]")
    print(f"전체 ZIP: {len(zip_files):,}개")
    print(f"전체 내부 파일: {total_files:,}개")

    print(
        f"압축 용량: "
        f"{compressed_size / 1024**3:.2f} GiB"
    )

    print(
        f"압축 해제 예상 용량: "
        f"{uncompressed_size / 1024**3:.2f} GiB"
    )

    print(f"이상 ZIP 및 샘플 오류: {error_count}개")

    print("\n[원본 라벨 JSON 예시]")

    for data_type, sample in samples.items():

        print(f"\n--- {data_type.upper()} ---")
        print(f"ZIP: {sample['zip_name']}")
        print(f"JSON: {sample['json_name']}")

        preview = json.dumps(
            sample["data"],
            ensure_ascii=False,
            indent=2
        )

        print(preview[:3000])

    print(f"\n결과 저장 경로: {output_dir}")
    print("데이터 구조 분석 완료!")


if __name__ == "__main__":
    main()