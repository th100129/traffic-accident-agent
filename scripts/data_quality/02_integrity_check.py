import argparse
import csv
import io
import math
import shutil
import tempfile
import zipfile

from pathlib import Path
from collections import Counter

import cv2
from PIL import Image
from tqdm import tqdm


IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp"
}

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv"
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="영상 및 이미지 무결성 검사"
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="ZIP별 검사 파일 수. 0이면 전체 검사"
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit은 0 이상이어야 합니다.")

    return args


def check_image(zf, member):

    # ZIP 내부 파일 읽기 및 CRC 검사
    data = zf.read(member)

    if not data:
        raise ValueError("빈 이미지 파일")

    # 이미지 구조 검사
    with Image.open(io.BytesIO(data)) as img:
        img.verify()

    # 실제 이미지 디코딩 검사
    with Image.open(io.BytesIO(data)) as img:

        img.load()

        width, height = img.size

        if width <= 0 or height <= 0:
            raise ValueError("잘못된 이미지 해상도")

    return {
        "width": width,
        "height": height,
        "fps": "",
        "expected_frames": "",
        "decoded_frames": "",
        "duration_sec": "",
        "status": "OK",
        "error": ""
    }


def check_video(zf, member, temp_dir):

    suffix = Path(member.filename).suffix

    temp_path = temp_dir / f"temp_video{suffix}"

    cap = None

    try:
        # 영상 하나만 임시 추출
        # 전체 ZIP 압축 해제 불필요
        with zf.open(member) as src:

            with temp_path.open("wb") as dst:

                shutil.copyfileobj(src, dst)

        cap = cv2.VideoCapture(str(temp_path))

        if not cap.isOpened():
            raise ValueError("영상 열기 실패")

        fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        expected_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if (
            not math.isfinite(fps)
            or fps <= 0
            or width <= 0
            or height <= 0
        ):
            raise ValueError("잘못된 영상 메타데이터")

        decoded_frames = 0

        # 영상의 모든 프레임 검사
        while True:

            success, frame = cap.read()

            if not success:
                break

            if frame is None or frame.size == 0:
                raise ValueError("빈 프레임 발견")

            decoded_frames += 1

        if decoded_frames == 0:
            raise ValueError("디코딩 가능한 프레임 없음")

        duration = decoded_frames / fps

        status = "OK"
        error = ""

        # 메타데이터와 실제 프레임 수 비교
        if (
            expected_frames > 0
            and expected_frames != decoded_frames
        ):

            status = "REVIEW"

            error = (
                f"프레임 수 불일치: "
                f"expected={expected_frames}, "
                f"decoded={decoded_frames}"
            )

        return {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "expected_frames": expected_frames,
            "decoded_frames": decoded_frames,
            "duration_sec": round(duration, 3),
            "status": status,
            "error": error
        }

    finally:

        if cap is not None:
            cap.release()

        # 검사 완료 후 임시 영상 삭제
        temp_path.unlink(missing_ok=True)


def main():

    args = parse_args()

    data_root = args.data_root.resolve()

    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    output_dir = (
        data_root.parent
        / "data_quality_reports"
        / "integrity"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    mode = (
        f"sample_{args.limit}"
        if args.limit > 0
        else "full"
    )

    # 원천 데이터 ZIP만 선택
    zip_files = sorted(
        path
        for path in data_root.rglob("*.zip")
        if path.name.startswith(("TS_", "VS_"))
    )

    if not zip_files:
        raise RuntimeError(
            "원천 데이터 ZIP을 찾을 수 없습니다."
        )

    result_path = (
        output_dir
        / f"integrity_results_{mode}.csv"
    )

    issue_path = (
        output_dir
        / f"integrity_issues_{mode}.csv"
    )

    fields = [
        "split",
        "category",
        "data_type",
        "zip_name",
        "file_name",
        "size_bytes",
        "width",
        "height",
        "fps",
        "expected_frames",
        "decoded_frames",
        "duration_sec",
        "status",
        "error"
    ]

    stats = Counter()
    archive_errors = 0

    print(f"\n검사 모드: {mode}")
    print(f"검사 대상 ZIP: {len(zip_files)}개\n")

    with tempfile.TemporaryDirectory() as temp:

        temp_dir = Path(temp)

        with (
            result_path.open(
                "w",
                encoding="utf-8-sig",
                newline=""
            ) as result_file,

            issue_path.open(
                "w",
                encoding="utf-8-sig",
                newline=""
            ) as issue_file
        ):

            result_writer = csv.DictWriter(
                result_file,
                fieldnames=fields
            )

            issue_writer = csv.DictWriter(
                issue_file,
                fieldnames=fields
            )

            result_writer.writeheader()
            issue_writer.writeheader()

            for zip_path in zip_files:

                split = (
                    "train"
                    if zip_path.name.startswith("TS_")
                    else "validation"
                )

                category = zip_path.stem.split("_")[-1]

                data_type = (
                    "video"
                    if "_영상_" in zip_path.name
                    else "image"
                )

                print(f"\n[{zip_path.name}]")

                extensions = (
                    VIDEO_EXTENSIONS
                    if data_type == "video"
                    else IMAGE_EXTENSIONS
                )

                try:

                    with zipfile.ZipFile(
                        zip_path,
                        "r"
                    ) as zf:

                        members = [
                            info
                            for info in zf.infolist()
                            if not info.is_dir()
                            and Path(
                                info.filename
                            ).suffix.lower() in extensions
                        ]

                        if not members:
                            raise ValueError(
                                "검사 대상 파일 없음"
                            )

                        # 샘플 검사 모드
                        if args.limit > 0:
                            members = members[:args.limit]

                        for member in tqdm(
                            members,
                            desc=data_type,
                            unit="file"
                        ):

                            row = {
                                field: ""
                                for field in fields
                            }

                            row.update({
                                "split": split,
                                "category": category,
                                "data_type": data_type,
                                "zip_name": zip_path.name,
                                "file_name": member.filename,
                                "size_bytes": member.file_size
                            })

                            try:

                                if data_type == "image":

                                    result = check_image(
                                        zf,
                                        member
                                    )

                                else:

                                    result = check_video(
                                        zf,
                                        member,
                                        temp_dir
                                    )

                                row.update(result)

                            except Exception as e:

                                row["status"] = "ERROR"

                                row["error"] = (
                                    f"{type(e).__name__}: {e}"
                                )

                            stats[
                                (
                                    split,
                                    data_type,
                                    row["status"]
                                )
                            ] += 1

                            result_writer.writerow(row)

                            if row["status"] != "OK":

                                issue_writer.writerow(row)

                        result_file.flush()
                        issue_file.flush()

                except Exception as e:

                    archive_errors += 1

                    row = {
                        field: ""
                        for field in fields
                    }

                    row.update({
                        "split": split,
                        "category": category,
                        "data_type": data_type,
                        "zip_name": zip_path.name,
                        "status": "ZIP_ERROR",
                        "error": str(e)
                    })

                    result_writer.writerow(row)
                    issue_writer.writerow(row)

                    print(f"ZIP 검사 실패: {e}")

    # 최종 통계
    print("\n" + "=" * 65)
    print("데이터 무결성 검사 결과")
    print("=" * 65)

    for key, count in sorted(stats.items()):

        split, data_type, status = key

        print(
            f"{split:12} | "
            f"{data_type:8} | "
            f"{status:8} | "
            f"{count:,}개"
        )

    total = sum(stats.values())

    normal = sum(
        count
        for key, count in stats.items()
        if key[-1] == "OK"
    )

    errors = sum(
        count
        for key, count in stats.items()
        if key[-1] == "ERROR"
    )

    review = sum(
        count
        for key, count in stats.items()
        if key[-1] == "REVIEW"
    )

    print("\n[전체 통계]")
    print(f"전체 검사 파일: {total:,}개")
    print(f"정상 파일: {normal:,}개")
    print(f"오류 파일: {errors:,}개")
    print(f"추가 검토 필요: {review:,}개")
    print(f"ZIP 검사 실패: {archive_errors:,}개")

    if total > 0:

        print(
            f"검사 파일 정상 비율: "
            f"{normal / total * 100:.2f}%"
        )

    print(f"\n전체 결과: {result_path}")
    print(f"이상 파일 목록: {issue_path}")
    print("\n데이터 무결성 검사 완료!")


if __name__ == "__main__":
    main()
