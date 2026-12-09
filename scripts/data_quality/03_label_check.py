
import argparse
import csv
import json
import zipfile

from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict

from tqdm import tqdm


VIDEO_REQUIRED_FIELDS = [
    "video_name",
    "accident_negligence_rate",
    "traffic_accident_type",
    "accident_object",
    "accident_place",
    "accident_place_feature",
    "vehicle_a_progress_info",
    "vehicle_b_progress_info"
]

IMAGE_REQUIRED_FIELDS = [
    "file_name",
    "width",
    "height",
    "video_file_name",
    "sequence_frame_number",
    "objects"
]

ISSUE_TYPES = [
    "MISSING_LABEL",
    "MISSING_SOURCE",
    "JSON_ERROR",
    "MISSING_FIELD",
    "NAME_MISMATCH",
    "INVALID_STRUCTURE",
    "AMBIGUOUS_MATCH",
    "MULTIPLE_LABELS",
    "PATH_REVIEW",
    "MISSING_ARCHIVE",
    "ARCHIVE_ERROR"
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Hub 데이터 라벨 정합성 검사"
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        required=True
    )

    return parser.parse_args()


def normalize_path(name):
    return PurePosixPath(name.replace("\\", "/"))


def get_stem(name):
    return normalize_path(name).stem.casefold()


def get_key(name):
    path = normalize_path(name)

    return (
        path.parent.name.casefold(),
        path.stem.casefold()
    )


def validate_label(data, data_type, member_name):

    issues = []

    if not isinstance(data, dict):
        return [
            ("INVALID_STRUCTURE", "JSON 최상위 구조 오류")
        ]

    if data_type == "video":

        target = data.get("video")

        if not isinstance(target, dict):
            return [
                ("INVALID_STRUCTURE", "video 필드 구조 오류")
            ]

        required_fields = VIDEO_REQUIRED_FIELDS
        name_field = "video_name"

    else:

        target = data
        required_fields = IMAGE_REQUIRED_FIELDS
        name_field = "file_name"

    # 필수 필드 검사
    # 과실비율 0 등 숫자 0은 정상값으로 처리
    for field in required_fields:

        value = target.get(field)

        if (
            field not in target
            or value is None
            or (
                isinstance(value, str)
                and not value.strip()
            )
        ):

            issues.append((
                "MISSING_FIELD",
                field
            ))

    # JSON 내부 파일명 검사
    file_name = target.get(name_field)

    if file_name is not None:

        if not isinstance(file_name, str):

            issues.append((
                "INVALID_STRUCTURE",
                f"{name_field} 자료형 오류"
            ))

        elif file_name.strip():

            if get_stem(file_name) != get_stem(member_name):

                issues.append((
                    "NAME_MISMATCH",
                    f"{name_field}={file_name}"
                ))

    # 이미지 라벨 구조 검사
    if data_type == "image":

        if not isinstance(target.get("objects"), list):

            issues.append((
                "INVALID_STRUCTURE",
                "objects가 리스트 형식이 아님"
            ))

        for field in ("width", "height"):

            value = target.get(field)

            if type(value) is not int or value <= 0:

                issues.append((
                    "INVALID_STRUCTURE",
                    f"{field}={value}"
                ))

        frame_number = target.get(
            "sequence_frame_number"
        )

        if (
            type(frame_number) is not int
            or frame_number < 0
        ):

            issues.append((
                "INVALID_STRUCTURE",
                f"sequence_frame_number={frame_number}"
            ))

        video_name = target.get("video_file_name")

        if (
            video_name is not None
            and not isinstance(video_name, str)
        ):

            issues.append((
                "INVALID_STRUCTURE",
                "video_file_name 자료형 오류"
            ))

    return issues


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

        for row in rows:

            writer.writerow({
                field: row.get(field, "")
                for field in fields
            })


def main():

    args = parse_args()

    data_root = args.data_root.resolve()

    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    output_dir = (
        data_root.parent
        / "data_quality_reports"
        / "labels"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    zip_files = sorted(
        data_root.rglob("*.zip")
    )

    groups = defaultdict(dict)

    # 원천 ZIP과 라벨 ZIP 그룹화
    # TS <-> TL
    # VS <-> VL
    for path in zip_files:

        prefix = path.name.split("_")[0]

        if prefix not in ("TS", "TL", "VS", "VL"):
            continue

        split = (
            "train"
            if prefix.startswith("T")
            else "validation"
        )

        role = (
            "source"
            if prefix.endswith("S")
            else "label"
        )

        group_key = (
            split,
            path.stem[3:]
        )

        if role in groups[group_key]:
            raise RuntimeError(
                f"중복 ZIP 그룹: {path}"
            )

        groups[group_key][role] = path

    if not groups:
        raise RuntimeError("검사 대상 ZIP 없음")

    all_issues = []
    summary = []
    total_stats = Counter()

    print(f"\n데이터 경로: {data_root}")
    print(f"검사 대상 ZIP 그룹: {len(groups)}개")

    for (split, group_name), paths in sorted(
        groups.items()
    ):

        data_type = (
            "video"
            if "_영상_" in group_name
            else "image"
        )

        category = group_name.split("_")[-1]

        source_path = paths.get("source")
        label_path = paths.get("label")

        stats = Counter()

        def add_issue(
            issue_type,
            source_name="",
            label_name="",
            detail=""
        ):

            all_issues.append({
                "split": split,
                "category": category,
                "data_type": data_type,
                "source_zip": (
                    source_path.name
                    if source_path else ""
                ),
                "label_zip": (
                    label_path.name
                    if label_path else ""
                ),
                "source_file": source_name,
                "label_file": label_name,
                "issue_type": issue_type,
                "detail": detail
            })

            stats[issue_type] += 1

        print(f"\n[{split} | {group_name}]")

        if source_path is None or label_path is None:

            add_issue(
                "MISSING_ARCHIVE",
                detail="원천 또는 라벨 ZIP 누락"
            )

        else:

            try:

                with (
                    zipfile.ZipFile(source_path) as source_zip,
                    zipfile.ZipFile(label_path) as label_zip
                ):

                    extensions = (
                        {".mp4"}
                        if data_type == "video"
                        else {".png", ".jpg", ".jpeg"}
                    )

                    source_members = [
                        info
                        for info in source_zip.infolist()
                        if not info.is_dir()
                        and normalize_path(
                            info.filename
                        ).suffix.lower() in extensions
                    ]

                    label_members = [
                        info
                        for info in label_zip.infolist()
                        if not info.is_dir()
                        and info.filename.lower().endswith(".json")
                    ]

                    stats["source_count"] = len(source_members)
                    stats["label_count"] = len(label_members)

                    source_by_key = defaultdict(list)
                    source_by_stem = defaultdict(list)

                    for index, info in enumerate(source_members):

                        source_by_key[
                            get_key(info.filename)
                        ].append(index)

                        source_by_stem[
                            get_stem(info.filename)
                        ].append(index)

                    matched = Counter()
                    ambiguous_sources = set()

                    for label_info in tqdm(
                        label_members,
                        desc="라벨 검사",
                        unit="json"
                    ):

                        label_name = label_info.filename

                        # 1차: 상위 폴더명 + 파일명 비교
                        candidates = source_by_key.get(
                            get_key(label_name),
                            []
                        )

                        # 2차: 파일명 비교
                        fallback = not candidates

                        if fallback:

                            candidates = source_by_stem.get(
                                get_stem(label_name),
                                []
                            )

                        source_name = ""

                        if len(candidates) == 1:

                            index = candidates[0]

                            source_name = (
                                source_members[index].filename
                            )

                            matched[index] += 1
                            stats["matched_labels"] += 1

                            if fallback:

                                add_issue(
                                    "PATH_REVIEW",
                                    source_name=source_name,
                                    label_name=label_name,
                                    detail="파일명 기준으로만 매칭"
                                )

                        elif len(candidates) > 1:

                            ambiguous_sources.update(
                                candidates
                            )

                            add_issue(
                                "AMBIGUOUS_MATCH",
                                label_name=label_name,
                                detail=(
                                    f"원천 파일 후보 "
                                    f"{len(candidates)}개"
                                )
                            )

                        else:

                            add_issue(
                                "MISSING_SOURCE",
                                label_name=label_name
                            )

                        # JSON 읽기 및 파싱 검사
                        try:

                            with label_zip.open(label_info) as f:

                                data = json.load(f)

                            stats["parsed_json"] += 1

                            validation_issues = validate_label(
                                data,
                                data_type,
                                label_name
                            )

                            for issue_type, detail in validation_issues:

                                add_issue(
                                    issue_type,
                                    source_name=source_name,
                                    label_name=label_name,
                                    detail=detail
                                )

                        except Exception as e:

                            add_issue(
                                "JSON_ERROR",
                                source_name=source_name,
                                label_name=label_name,
                                detail=f"{type(e).__name__}: {e}"
                            )

                    # 라벨 누락 및 중복 매칭 검사
                    for index, info in enumerate(source_members):

                        if matched[index] == 0:

                            if index not in ambiguous_sources:

                                add_issue(
                                    "MISSING_LABEL",
                                    source_name=info.filename
                                )

                        elif matched[index] > 1:

                            add_issue(
                                "MULTIPLE_LABELS",
                                source_name=info.filename,
                                detail=(
                                    f"연결된 라벨 "
                                    f"{matched[index]}개"
                                )
                            )

                    stats["matched_sources"] = sum(
                        count > 0
                        for count in matched.values()
                    )

                    stats["unique_matches"] = sum(
                        count == 1
                        and index not in ambiguous_sources
                        for index, count in matched.items()
                    )

            except Exception as e:

                add_issue(
                    "ARCHIVE_ERROR",
                    detail=f"{type(e).__name__}: {e}"
                )

        total_stats.update(stats)

        summary.append({
            "split": split,
            "category": category,
            "data_type": data_type,
            **dict(stats)
        })

    # 이상 항목 저장
    issue_fields = [
        "split",
        "category",
        "data_type",
        "source_zip",
        "label_zip",
        "source_file",
        "label_file",
        "issue_type",
        "detail"
    ]

    issue_path = output_dir / "label_issues.csv"

    save_csv(
        issue_path,
        all_issues,
        issue_fields
    )

    # 그룹별 통계 저장
    summary_fields = [
        "split",
        "category",
        "data_type",
        "source_count",
        "label_count",
        "matched_sources",
        "matched_labels",
        "unique_matches",
        "parsed_json"
    ] + ISSUE_TYPES

    summary_path = output_dir / "label_summary.csv"

    normalized_summary = [
        {
            field: row.get(field, 0)
            for field in summary_fields
        }
        for row in summary
    ]

    save_csv(
        summary_path,
        normalized_summary,
        summary_fields
    )

    # 최종 통계 출력
    print("\n" + "=" * 65)
    print("라벨 정합성 검사 결과")
    print("=" * 65)

    print(
        f"전체 원천 파일: "
        f"{total_stats['source_count']:,}개"
    )

    print(
        f"전체 라벨 파일: "
        f"{total_stats['label_count']:,}개"
    )

    print(
        f"매칭된 원천 파일: "
        f"{total_stats['matched_sources']:,}개"
    )

    print(
        f"일대일 매칭 원천 파일: "
        f"{total_stats['unique_matches']:,}개"
    )

    print(
        f"JSON 파싱 성공: "
        f"{total_stats['parsed_json']:,}개"
    )

    print("\n[오류 유형별 통계]")

    for issue_type in ISSUE_TYPES:

        print(
            f"{issue_type:22} | "
            f"{total_stats[issue_type]:,}건"
        )

    print(
        f"\n전체 이상 항목: "
        f"{len(all_issues):,}건"
    )

    print(f"\n요약 결과: {summary_path}")
    print(f"이상 목록: {issue_path}")

    print("\n라벨 정합성 검사 완료!")


if __name__ == "__main__":
    main()
