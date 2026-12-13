"""정제 라벨을 영상별 QA로 변환한다. accident_types.py와 같은 폴더에 둔다.
기본 출력은 저장소 외부 label_qa_output. --video-prefix로 영상 상대 경로 지정.
"""
import argparse
from pathlib import PurePosixPath
import csv
import json
from pathlib import Path
from collections import Counter
from accident_types import make_accident_type_qa

# 1. 프로젝트 및 데이터 경로 설정
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT.parent / "curated_balanced"

PLACE_ANSWERS = {
    7: "신호등이 없는 횡단보도입니다.",
    8: "신호등이 있는 횡단보도입니다.",
    9: "횡단보도가 없는 곳입니다.",
    10: "신호등이 없는 횡단보도 부근입니다.",
    11: "신호등이 있는 횡단보도 부근입니다."
}

# PDF 기반 도로 환경 코드 매핑
ROAD_ENVIRONMENT_ANSWERS = {
    25: "사고 지점은 직선 도로입니다.",
    26: "차량이 교차로를 통과한 후의 지점입니다.",
    27: "차량이 교차로를 통과하기 전의 지점입니다.",
    28: "대로와 소로가 만나는 교차로입니다.",
    29: "폭이 같은 도로가 만나는 교차로입니다.",
    30: "중앙선이 없는 단일로입니다.",
    31: "보도와 차도가 있는 도로입니다.",
    32: "보도와 차도가 구분되어 있지 않은 도로입니다.",
    33: "보행자 전용도로입니다.",
    34: "차도가 아닌 장소입니다.",
    35: "차량이 횡단보도를 통과한 후의 지점입니다.",
    36: "차량이 횡단보도를 통과하기 전의 지점입니다."
}

# PDF 기반 보행자 행동 코드 매핑
PEDESTRIAN_ACTION_ANSWERS = {
    62: "횡단보도를 건너고 있었습니다.",
    63: "적색 신호에 횡단을 시작했으며 충돌 당시에도 적색 신호였습니다.",
    64: "적색 신호에 횡단을 시작했으며 충돌 당시에는 녹색 또는 녹색 점멸 신호였습니다.",
    65: "녹색 신호에 횡단을 시작했으며 충돌 당시에는 녹색 또는 녹색 점멸 신호였습니다.",
    66: "녹색 또는 녹색 점멸 신호에 횡단을 시작했으며 충돌 당시에는 적색 신호였습니다.",
    67: "적색 신호에 횡단을 시작했으며 충돌 당시에는 녹색 신호였습니다.",
    68: "녹색 신호에 횡단을 시작했으며 충돌 당시에는 적색 신호였습니다.",
    69: "녹색 점멸 신호에 횡단을 시작했으며 충돌 당시에는 적색 신호였습니다.",
    70: "녹색 점멸 신호에 횡단을 시작했으며 충돌 당시에도 녹색 점멸 신호였습니다.",
    71: "소로를 횡단하고 있었습니다.",
    72: "대로를 횡단하고 있었습니다.",
    73: "도로를 횡단하고 있었습니다.",
    74: "보도를 걷고 있었습니다.",
    75: "보도 공사나 퇴적토 등의 사유로 차도를 걷고 있었습니다.",
    76: "보도와 차도의 경계에서 1m 이내의 차도를 걷고 있었습니다.",
    77: "보도와 차도의 경계에서 1m 이상 떨어진 차도를 걷고 있었습니다.",
    78: "차도에서 놀거나 누워 있는 등의 행동을 하고 있었습니다.",
    79: "차도의 가장자리를 걷고 있었습니다.",
    80: "차도의 중앙 부분을 걷고 있었습니다.",
    81: "보행자 전용도로를 걷고 있었습니다.",
    82: "후진하는 차량의 뒷부분에서 3m 이내의 거리를 두고 횡단하고 있었습니다.",
    83: "후진하는 차량의 뒷부분에서 3m 이상의 거리를 두고 횡단하고 있었습니다.",
    84: "횡단보도에서 10m 이내의 지점을 횡단하고 있었습니다.",
    85: "녹색 신호에 횡단보도에서 10m 이내의 지점을 횡단하고 있었습니다.",
    86: "적색 신호에 횡단보도에서 10m 이내의 지점을 횡단하고 있었습니다."
}

# PDF 기반 차량 행동 코드 매핑
VEHICLE_ACTION_ANSWERS = {
    24: "직진하고 있었습니다.",
    52: "적색 신호에 직진하고 있었습니다.",
    53: "녹색 신호에 직진하고 있었습니다.",
    54: "적색 신호에 좌회전하고 있었습니다.",
    55: "녹색 좌회전 신호에 좌회전하고 있었습니다.",
    56: "황색 신호에 좌회전하고 있었습니다.",
    72: "녹색 직진 신호에 직진하고 있었습니다.",
    73: "녹색 우회전 신호에 우회전하고 있었습니다.",
    74: "황색 신호에 직진하고 있었습니다.",
    75: "황색 우회전 신호에 우회전하고 있었습니다.",
    76: "적색 우회전 신호에 우회전하고 있었습니다.",
    77: "소로를 주행하고 있었습니다.",
    78: "대로를 주행하고 있었습니다.",
    79: "교차로를 주행하고 있었습니다.",
    80: "보도를 침범하고 있었습니다.",
    81: "차도를 주행하고 있었습니다.",
    82: "보행자 전용도로를 주행하고 있었습니다.",
    83: "후진하고 있었습니다.",
    84: "적색 신호에 직진 또는 좌회전하고 있었습니다.",
    85: "황색 신호에 직진 또는 좌회전하고 있었습니다.",
    86: "녹색 신호에 직진하거나 녹색 좌회전 신호에 좌회전하고 있었습니다."
}


# 2. JSONL 데이터 불러오기
def load_labels(file_path):
    labels = []

    with open(file_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                labels.append(json.loads(line))

    return labels

# 3. Manifest 데이터 불러오기
def load_manifest(file_path):
    manifest = {}

    with open(file_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for row in reader:

            # 최종 정제 데이터만 사용
            if row["retained"] != "1":
                continue

            video_id = row["video_id"]

            # 중복 영상 ID 검사
            if video_id in manifest:
                raise ValueError(f"Manifest ID 중복: {video_id}")

            manifest[video_id] = row

    return manifest


# 4. JSON 라벨과 Manifest 정합성 검사
def validate_labels(labels, manifest):

    label_ids = [label["video_id"] for label in labels]

    # JSONL 내부 중복 검사
    if len(label_ids) != len(set(label_ids)):
        raise ValueError("JSONL 영상 ID 중복 발생")

    # 영상 ID 일치 여부 검사
    if set(label_ids) != set(manifest.keys()):
        raise ValueError("JSONL과 Manifest 영상 ID 불일치")

    group_splits = {}

    for label in labels:
        video_id = label["video_id"]
        row = manifest[video_id]

        # Split 검사
        if label["split"] != row["final_split"]:
            raise ValueError(f"Split 불일치: {video_id}")

        # 사고 그룹 검사
        if label["group_id"] != row["group_id"]:
            raise ValueError(f"Group ID 불일치: {video_id}")

        # QA 활용 조건 검사
        for key, value in label["eligibility"].items():
            if value not in (0, 1) or value != int(row[key]):
                raise ValueError(
                    f"QA 활용 조건 오류: {video_id}, {key}"
                )

        # 동일 사고 그룹의 Split 중복 검사
        group_id = label["group_id"]
        split = label["split"]

        if group_id in group_splits:
            if group_splits[group_id] != split:
                raise ValueError(
                    f"Split 간 데이터 누수 발생: {group_id}"
                )

        group_splits[group_id] = split

    print("\n[데이터 정합성 검증 결과]")
    print(f"최종 Manifest 영상 수: {len(manifest)}")
    print(f"전체 사고 후보 그룹 수: {len(group_splits)}")
    print("영상 ID 중복 검사: PASS")
    print("영상 ID 일치 검사: PASS")
    print("Split 일치 검사: PASS")
    print("Group ID 일치 검사: PASS")
    print("QA 활용 조건 검사: PASS")
    print("Split 간 그룹 중복 검사: PASS")



FACTORS = {
    "accident_place": ("accident_place", PLACE_ANSWERS,
        "횡단보도와 신호등을 기준으로 사고가 난 장소는 어디인가요?"),
    "road_environment": ("accident_place_feature", ROAD_ENVIRONMENT_ANSWERS,
        "사고 지점의 도로 환경이나 위치에는 어떤 특징이 있나요?"),
    "pedestrian_action": ("vehicle_a_progress_info", PEDESTRIAN_ACTION_ANSWERS,
        "사고 당시 보행자는 어떤 행동을 하고 있었나요?"),
    "vehicle_action": ("vehicle_b_progress_info", VEHICLE_ACTION_ANSWERS,
        "사고 당시 차량은 어떻게 이동하고 있었나요?"),
}
SPLITS = {"train": 659, "validation": 82, "test": 82}


def make_factor_qa(label, category):
    field, answers, question = FACTORS[category]
    code = label["original_label"].get(field)
    allowed = label["eligibility"]["factor_qa_eligible"] == 1
    answer = answers.get(code) if allowed else None
    return {
        "qa_id": f"{label['video_id']}_{category}_01",
        "category": category, "question": question, "answer": answer,
        "source": ["label", "pdf"], "is_valid": answer is not None,
    }


def check_splits(data, labels):
    for split, size in SPLITS.items():
        with (data / f"{split}_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        expected = {(x["video_id"], x["group_id"], x["split"])
                    for x in labels if x["split"] == split}
        actual = {(x["video_id"], x["group_id"], x["final_split"]) for x in rows}
        if actual != expected or len(rows) != size or len(expected) != size:
            raise ValueError(f"{split} Manifest 불일치")
    if len(labels) != sum(SPLITS.values()):
        raise ValueError("전체 영상 수 오류")


def build_records(labels, manifest, prefix):
    records, seen = [], set()
    for label in labels:
        vid = label["video_id"]
        filename = manifest[vid]["source_file"]
        if filename != vid + ".mp4":
            raise ValueError(f"영상 파일명 확인 필요: {vid}")
        pairs = [make_accident_type_qa(label)]
        pairs.extend(make_factor_qa(label, category) for category in FACTORS)
        for category, qa in zip(["accident_type", *FACTORS], pairs):
            key = qa["qa_id"]
            if key in seen or key != f"{vid}_{category}_01" or qa["category"] != category:
                raise ValueError(f"QA ID 또는 유형 오류: {key}")
            seen.add(key)
            answer = qa["answer"]
            if qa["is_valid"] != (answer is not None) or (answer is not None and not answer.strip()):
                raise ValueError(f"답변 유효성 오류: {key}")
            flag = "type_qa_eligible" if category == "accident_type" else "factor_qa_eligible"
            if qa["is_valid"] != bool(label["eligibility"][flag]):
                raise ValueError(f"활용 조건과 매핑 결과 불일치: {key}")
        records.append({
            "video_id": vid, "group_id": label["group_id"],
            "video_path": str(PurePosixPath(prefix) / filename),
            "split": label["split"], "qa_pairs": pairs,
        })
    return records


def save_results(records, output):
    output.mkdir(parents=True, exist_ok=True)
    target = output / "label_qa.jsonl"
    with target.open("w", encoding="utf-8") as f:
        for row in records:
            print(json.dumps(row, ensure_ascii=False), file=f)
    if load_labels(target) != records:
        raise ValueError("저장 후 JSONL 검증 실패")

    with (output / "label_qa_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "category", "total", "valid", "invalid", "valid_pct"])
        for split in [*SPLITS, "all"]:
            pairs = [q for r in records if split == "all" or r["split"] == split
                     for q in r["qa_pairs"]]
            counts = Counter(q["category"] for q in pairs)
            valid = Counter(q["category"] for q in pairs if q["is_valid"])
            for category in ["accident_type", *FACTORS, "all"]:
                n = len(pairs) if category == "all" else counts[category]
                v = sum(valid.values()) if category == "all" else valid[category]
                writer.writerow([split, category, n, v, n-v, f"{100*v/n:.2f}"])
            print(f"{split}: 전체 {len(pairs)}, 유효 {sum(valid.values())}")
    print(f"저장 위치: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT.parent / "label_qa_output")
    parser.add_argument("--video-prefix", default="videos", help="추출 영상의 상대 경로")
    args = parser.parse_args()
    labels = load_labels(args.data_dir / "refined_labels.jsonl")
    manifest = load_manifest(args.data_dir / "master_manifest.csv")
    validate_labels(labels, manifest)
    check_splits(args.data_dir, labels)
    records = build_records(labels, manifest, args.video_prefix)
    save_results(records, args.output_dir)


if __name__ == "__main__":
    main()
