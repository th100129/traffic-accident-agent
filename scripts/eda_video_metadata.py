import csv
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

root = Path(input("01.데이터 폴더 경로: ").strip().strip('"'))
splits = ("1.Training", "2.Validation")
video_extensions = {".mp4", ".avi", ".mov", ".mkv"}

if not all((root / split).is_dir() for split in splits):
    raise SystemExit("1.Training과 2.Validation이 들어 있는 01.데이터 폴더를 입력해 주세요.")

ffprobe = shutil.which("ffprobe")
if ffprobe is None:
    raise SystemExit("ffprobe를 찾을 수 없어요. VS Code 터미널에서 ffprobe -version을 확인해 주세요.")


def read_metadata(video_path):
    result = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate:format=duration",
            "-of", "json", str(video_path),
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "ffprobe 실행 실패")

    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise ValueError("영상 스트림을 찾을 수 없음")

    stream = streams[0]
    fps = Fraction(stream["avg_frame_rate"])
    if fps <= 0:
        raise ValueError("평균 FPS를 확인할 수 없음")

    return [
        float(data["format"]["duration"]),
        stream["width"],
        stream["height"],
        round(float(fps), 6),
    ]


output = Path(__file__).with_name("video_metadata.csv")
success = 0
video_errors = 0
zip_errors = 0

with TemporaryDirectory() as temp_dir, output.open(
    "w", newline="", encoding="utf-8-sig"
) as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow([
        "split", "category", "zip_name", "video_file",
        "duration_sec", "width", "height", "avg_fps", "error",
    ])

    for split in splits:
        split_dir = root / split
        for archive in sorted(split_dir.rglob("*_차대보행자_영상_*.zip")):
            if not any(
                part.startswith("원천데이터")
                for part in archive.relative_to(split_dir).parts[:-1]
            ):
                continue

            category = archive.stem.split("_차대보행자_영상_", 1)[1]
            print(f"[{split}] {category} 처리 중", flush=True)

            try:
                with ZipFile(archive) as zip_file:
                    for entry in zip_file.infolist():
                        suffix = Path(entry.filename).suffix.lower()
                        if entry.is_dir() or suffix not in video_extensions:
                            continue

                        video_path = Path(temp_dir) / f"sample{suffix}"
                        row = [split, category, archive.name, entry.filename]
                        try:
                            with zip_file.open(entry) as source, video_path.open("wb") as target:
                                shutil.copyfileobj(source, target)
                            writer.writerow(row + read_metadata(video_path) + [""])
                            success += 1
                        except (OSError, ValueError, KeyError, ZeroDivisionError,
                                BadZipFile, subprocess.TimeoutExpired) as error:
                            writer.writerow(row + ["", "", "", "", str(error)])
                            video_errors += 1
                        finally:
                            video_path.unlink(missing_ok=True)
            except (OSError, BadZipFile) as error:
                writer.writerow([split, category, archive.name, "", "", "", "", "", str(error)])
                zip_errors += 1

print(f"\n영상 {success + video_errors:,}개 | 성공 {success:,}개 | 영상 오류 {video_errors:,}개")
print(f"ZIP 읽기 오류 {zip_errors:,}개")
print(f"저장 경로: {output}")