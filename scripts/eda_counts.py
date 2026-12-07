from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZipFile

root = Path(input("01.데이터 폴더 경로: ").strip().strip('"'))
if not root.is_dir():
    raise SystemExit("폴더를 찾을 수 없어요. 탐색기 주소를 다시 확인해 주세요.")

extensions = {
    "영상": {".mp4", ".avi", ".mov", ".mkv"},
    "이미지": {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"},
}

for split in ("1.Training", "2.Validation"):
    split_dir = root / split
    archives = sorted(
        path
        for path in split_dir.rglob("*.zip")
        if any(
            part.startswith("원천데이터")
            for part in path.relative_to(split_dir).parts[:-1]
        )
        and "_차대보행자_" in path.stem
    )

    print(f"\n[{split}] 원천 ZIP {len(archives):,}개")
    totals = Counter()
    failed = 0

    for archive in archives:
        kind, separator, category = archive.stem.split("_차대보행자_", 1)[1].partition("_")
        if kind not in extensions or not separator or not category:
            print(f"확인 필요 | {archive.name}")
            failed += 1
            continue

        try:
            with ZipFile(archive) as zip_file:
                suffix_counts = Counter(
                    Path(entry.filename).suffix.lower()
                    for entry in zip_file.infolist()
                    if not entry.is_dir()
                )
        except (BadZipFile, OSError) as error:
            print(f"읽기 실패 | {archive.name} | {error}")
            failed += 1
            continue

        count = sum(suffix_counts[ext] for ext in extensions[kind])
        totals[kind] += count
        print(f"{kind} | {category} | {count:,}개")

        other = suffix_counts.keys() - extensions[kind]
        if other:
            print("  기타 확장자:", {ext or "(없음)": suffix_counts[ext] for ext in sorted(other)})

    print(f"집계 합계 | 영상 {totals['영상']:,}개 | 이미지 {totals['이미지']:,}개")
    if failed or not archives:
        print("ZIP 목록과 오류를 확인한 뒤 최종 합계를 확정해 주세요.")