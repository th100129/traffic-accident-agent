
import argparse
import csv
import shutil
import subprocess
import tempfile
import zipfile
import time

from pathlib import Path
from collections import Counter
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="FFmpeg 기반 영상 정밀 무결성 검사"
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
        help="ZIP별 검사 영상 수. 0이면 전체 검사"
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="영상별 최대 FFmpeg 실행 시간(초)"
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit은 0 이상이어야 합니다.")

    if args.timeout <= 0:
        parser.error("--timeout은 양수여야 합니다.")

    return args


def check_video(zf, member, temp_dir, ffmpeg, timeout):

    start_time = time.perf_counter()

    temp_path = temp_dir / "temp_video.mp4"

    result = {
        "status": "OK",
        "return_code": "",
        "error": "",
        "elapsed_sec": ""
    }

    try:
        # ZIP 내부 영상 하나만 임시 추출
        # 읽는 과정에서 ZIP CRC도 확인
        with zf.open(member) as src:
            with temp_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)

        if temp_path.stat().st_size == 0:
            raise ValueError("빈 영상 파일")

        # FFmpeg 정밀 디코딩 검사
        command = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-v", "error",
            "-xerror",
            "-err_detect", "explode",
            "-i", str(temp_path),
            "-map", "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-f", "null",
            "-"
        ]

        process = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout
        )

        stderr = process.stderr.strip()

        result["return_code"] = process.returncode

        if process.returncode != 0 or stderr:
            result["status"] = "ERROR"

            result["error"] = (
                stderr
                or "FFmpeg 디코딩 실패"
            )

    except subprocess.TimeoutExpired:
        result["status"] = "TIMEOUT"

        result["error"] = (
            f"FFmpeg 검사 시간 초과: {timeout}초"
        )

    except Exception as e:
        result["status"] = "CHECK_ERROR"

        result["error"] = (
            f"{type(e).__name__}: {e}"
        )

    finally:
        temp_path.unlink(missing_ok=True)

        result["elapsed_sec"] = round(
            time.perf_counter() - start_time,
            3
        )

    return result


def save_csv(path, rows, fields):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    args = parse_args()

    data_root = args.data_root.resolve()

    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    ffmpeg = shutil.which("ffmpeg")

    if ffmpeg is None:
        raise RuntimeError(
            "FFmpeg가 설치되어 있지 않거나 PATH에 없습니다."
        )

    report_root = (
        data_root.parent
        / "data_quality_reports"
    )

    output_dir = report_root / "ffmpeg"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    mode = (
        f"sample_{args.limit}"
        if args.limit > 0
        else "full"
    )

    # 원천 영상 ZIP만 선택
    zip_files = sorted(
        path
        for path in data_root.rglob("*.zip")
        if path.name.startswith(("TS_", "VS_"))
        and "_영상_" in path.name
    )

    if not zip_files:
        raise RuntimeError("영상 ZIP을 찾을 수 없습니다.")

    fields = [
        "split",
        "category",
        "data_type",
        "zip_name",
        "file_name",
        "size_bytes",
        "status",
        "return_code",
        "error",
        "elapsed_sec"
    ]

    results = []
    issues = []
    stats = Counter()

    archive_errors = 0

    start_time = time.perf_counter()

    print(f"\nFFmpeg 경로: {ffmpeg}")
    print(f"검사 모드: {mode}")
    print(f"검사 대상 ZIP: {len(zip_files)}개")

    # D드라이브 분석 결과 폴더에 임시 영상 저장
    with tempfile.TemporaryDirectory(
        dir=output_dir
    ) as temp:

        temp_dir = Path(temp)

        for zip_path in zip_files:

            split = (
                "train"
                if zip_path.name.startswith("TS_")
                else "validation"
            )

            category = zip_path.stem.split("_")[-1]

            print(f"\n[{zip_path.name}]")

            try:
                with zipfile.ZipFile(
                    zip_path, "r"
                ) as zf:

                    members = [
                        info
                        for info in zf.infolist()
                        if not info.is_dir()
                        and info.filename.lower().endswith(".mp4")
                    ]

                    if not members:
                        raise ValueError("영상 파일 없음")

                    if args.limit > 0:
                        members = members[:args.limit]

                    for member in tqdm(
                        members,
                        desc="FFmpeg 검사",
                        unit="video"
                    ):

                        row = {
                            "split": split,
                            "category": category,
                            "data_type": "video",
                            "zip_name": zip_path.name,
                            "file_name": member.filename,
                            "size_bytes": member.file_size
                        }

                        result = check_video(
                            zf,
                            member,
                            temp_dir,
                            ffmpeg,
                            args.timeout
                        )

                        row.update(result)

                        results.append(row)

                        stats[
                            (split, row["status"])
                        ] += 1

                        if row["status"] != "OK":

                            issues.append(row)

                            tqdm.write(
                                f"[{row['status']}] "
                                f"{member.filename}"
                            )

            except Exception as e:

                archive_errors += 1

                row = {
                    field: ""
                    for field in fields
                }

                row.update({
                    "split": split,
                    "category": category,
                    "data_type": "video",
                    "zip_name": zip_path.name,
                    "status": "ZIP_ERROR",
                    "error": str(e)
                })

                issues.append(row)

                tqdm.write(
                    f"[ZIP_ERROR] {zip_path.name}: {e}"
                )

    # 검사 결과 저장
    result_path = (
        output_dir
        / f"ffmpeg_results_{mode}.csv"
    )

    issue_path = (
        output_dir
        / f"ffmpeg_issues_{mode}.csv"
    )

    save_csv(
        result_path,
        results,
        fields
    )

    save_csv(
        issue_path,
        issues,
        fields
    )

    # 결과 통계
    total = len(results)

    normal = sum(
        row["status"] == "OK"
        for row in results
    )

    errors = sum(
        row["status"] == "ERROR"
        for row in results
    )

    unresolved = sum(
        row["status"] in ("TIMEOUT", "CHECK_ERROR")
        for row in results
    )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("FFmpeg 영상 정밀 검사 결과")
    print("=" * 65)

    for key, count in sorted(stats.items()):

        split, status = key

        print(
            f"{split:12} | "
            f"{status:12} | "
            f"{count:,}개"
        )

    print("\n[전체 통계]")
    print(f"전체 검사 영상: {total:,}개")
    print(f"정상 영상: {normal:,}개")
    print(f"디코딩 오류 영상: {errors:,}개")
    print(f"검사 미확정 영상: {unresolved:,}개")
    print(f"ZIP 오류: {archive_errors:,}개")

    if total > 0:
        print(
            f"정상 비율: "
            f"{normal / total * 100:.4f}%"
        )

    print(
        f"전체 검사 소요 시간: "
        f"{elapsed / 60:.2f}분"
    )

    print(f"\n전체 결과: {result_path}")
    print(f"이상 영상 목록: {issue_path}")

    print("\nFFmpeg 영상 정밀 검사 완료!")


if __name__ == "__main__":
    main()

import argparse
import csv
import shutil
import subprocess
import tempfile
import zipfile
import time

from pathlib import Path
from collections import Counter
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="FFmpeg 기반 영상 정밀 무결성 검사"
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
        help="ZIP별 검사 영상 수. 0이면 전체 검사"
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="영상별 최대 FFmpeg 실행 시간(초)"
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit은 0 이상이어야 합니다.")

    if args.timeout <= 0:
        parser.error("--timeout은 양수여야 합니다.")

    return args


def check_video(zf, member, temp_dir, ffmpeg, timeout):

    start_time = time.perf_counter()

    temp_path = temp_dir / "temp_video.mp4"

    result = {
        "status": "OK",
        "return_code": "",
        "error": "",
        "elapsed_sec": ""
    }

    try:
        # ZIP 내부 영상 하나만 임시 추출
        # 읽는 과정에서 ZIP CRC도 확인
        with zf.open(member) as src:
            with temp_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)

        if temp_path.stat().st_size == 0:
            raise ValueError("빈 영상 파일")

        # FFmpeg 정밀 디코딩 검사
        command = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-v", "error",
            "-xerror",
            "-err_detect", "explode",
            "-i", str(temp_path),
            "-map", "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-f", "null",
            "-"
        ]

        process = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout
        )

        stderr = process.stderr.strip()

        result["return_code"] = process.returncode

        if process.returncode != 0 or stderr:
            result["status"] = "ERROR"

            result["error"] = (
                stderr
                or "FFmpeg 디코딩 실패"
            )

    except subprocess.TimeoutExpired:
        result["status"] = "TIMEOUT"

        result["error"] = (
            f"FFmpeg 검사 시간 초과: {timeout}초"
        )

    except Exception as e:
        result["status"] = "CHECK_ERROR"

        result["error"] = (
            f"{type(e).__name__}: {e}"
        )

    finally:
        temp_path.unlink(missing_ok=True)

        result["elapsed_sec"] = round(
            time.perf_counter() - start_time,
            3
        )

    return result


def save_csv(path, rows, fields):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    args = parse_args()

    data_root = args.data_root.resolve()

    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    ffmpeg = shutil.which("ffmpeg")

    if ffmpeg is None:
        raise RuntimeError(
            "FFmpeg가 설치되어 있지 않거나 PATH에 없습니다."
        )

    report_root = (
        data_root.parent
        / "data_quality_reports"
    )

    output_dir = report_root / "ffmpeg"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    mode = (
        f"sample_{args.limit}"
        if args.limit > 0
        else "full"
    )

    # 원천 영상 ZIP만 선택
    zip_files = sorted(
        path
        for path in data_root.rglob("*.zip")
        if path.name.startswith(("TS_", "VS_"))
        and "_영상_" in path.name
    )

    if not zip_files:
        raise RuntimeError("영상 ZIP을 찾을 수 없습니다.")

    fields = [
        "split",
        "category",
        "data_type",
        "zip_name",
        "file_name",
        "size_bytes",
        "status",
        "return_code",
        "error",
        "elapsed_sec"
    ]

    results = []
    issues = []
    stats = Counter()

    archive_errors = 0

    start_time = time.perf_counter()

    print(f"\nFFmpeg 경로: {ffmpeg}")
    print(f"검사 모드: {mode}")
    print(f"검사 대상 ZIP: {len(zip_files)}개")

    # D드라이브 분석 결과 폴더에 임시 영상 저장
    with tempfile.TemporaryDirectory(
        dir=output_dir
    ) as temp:

        temp_dir = Path(temp)

        for zip_path in zip_files:

            split = (
                "train"
                if zip_path.name.startswith("TS_")
                else "validation"
            )

            category = zip_path.stem.split("_")[-1]

            print(f"\n[{zip_path.name}]")

            try:
                with zipfile.ZipFile(
                    zip_path, "r"
                ) as zf:

                    members = [
                        info
                        for info in zf.infolist()
                        if not info.is_dir()
                        and info.filename.lower().endswith(".mp4")
                    ]

                    if not members:
                        raise ValueError("영상 파일 없음")

                    if args.limit > 0:
                        members = members[:args.limit]

                    for member in tqdm(
                        members,
                        desc="FFmpeg 검사",
                        unit="video"
                    ):

                        row = {
                            "split": split,
                            "category": category,
                            "data_type": "video",
                            "zip_name": zip_path.name,
                            "file_name": member.filename,
                            "size_bytes": member.file_size
                        }

                        result = check_video(
                            zf,
                            member,
                            temp_dir,
                            ffmpeg,
                            args.timeout
                        )

                        row.update(result)

                        results.append(row)

                        stats[
                            (split, row["status"])
                        ] += 1

                        if row["status"] != "OK":

                            issues.append(row)

                            tqdm.write(
                                f"[{row['status']}] "
                                f"{member.filename}"
                            )

            except Exception as e:

                archive_errors += 1

                row = {
                    field: ""
                    for field in fields
                }

                row.update({
                    "split": split,
                    "category": category,
                    "data_type": "video",
                    "zip_name": zip_path.name,
                    "status": "ZIP_ERROR",
                    "error": str(e)
                })

                issues.append(row)

                tqdm.write(
                    f"[ZIP_ERROR] {zip_path.name}: {e}"
                )

    # 검사 결과 저장
    result_path = (
        output_dir
        / f"ffmpeg_results_{mode}.csv"
    )

    issue_path = (
        output_dir
        / f"ffmpeg_issues_{mode}.csv"
    )

    save_csv(
        result_path,
        results,
        fields
    )

    save_csv(
        issue_path,
        issues,
        fields
    )

    # 결과 통계
    total = len(results)

    normal = sum(
        row["status"] == "OK"
        for row in results
    )

    errors = sum(
        row["status"] == "ERROR"
        for row in results
    )

    unresolved = sum(
        row["status"] in ("TIMEOUT", "CHECK_ERROR")
        for row in results
    )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("FFmpeg 영상 정밀 검사 결과")
    print("=" * 65)

    for key, count in sorted(stats.items()):

        split, status = key

        print(
            f"{split:12} | "
            f"{status:12} | "
            f"{count:,}개"
        )

    print("\n[전체 통계]")
    print(f"전체 검사 영상: {total:,}개")
    print(f"정상 영상: {normal:,}개")
    print(f"디코딩 오류 영상: {errors:,}개")
    print(f"검사 미확정 영상: {unresolved:,}개")
    print(f"ZIP 오류: {archive_errors:,}개")

    if total > 0:
        print(
            f"정상 비율: "
            f"{normal / total * 100:.4f}%"
        )

    print(
        f"전체 검사 소요 시간: "
        f"{elapsed / 60:.2f}분"
    )

    print(f"\n전체 결과: {result_path}")
    print(f"이상 영상 목록: {issue_path}")

    print("\nFFmpeg 영상 정밀 검사 완료!")


if __name__ == "__main__":
    main()
