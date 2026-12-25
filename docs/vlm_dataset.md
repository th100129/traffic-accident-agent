# VLM Dataset & DataLoader

## 1. Overview

교통사고 VQA 데이터셋을 Qwen3.5-4B 모델의 학습 입력 형식으로
변환하기 위한 Dataset 및 DataLoader 파이프라인이다.

- QA JSONL 로딩 및 개별 학습 샘플 변환
- Video QA / Image QA 입력 구분
- Manifest 기반 원본 영상 경로 매핑
- BBox evidence 기반 원본 이미지 로딩
- 영상 프레임 샘플링 및 이미지 전처리
- Qwen3.5-4B Processor 기반 입력 변환
- Batch 처리 및 학습용 labels 생성

## 2. File Structure

| File | Description |
|---|---|
| `apps/ai-server/src/vlm/qa_loader.py` | QA JSONL 로딩 및 유효 샘플 필터링 |
| `apps/ai-server/src/preprocessing/media_resolver.py` | 영상 및 이미지 경로 매핑 |
| `apps/ai-server/src/preprocessing/media_loader.py` | 미디어 로딩, 프레임 샘플링 및 전처리 |
| `apps/ai-server/src/vlm/dataset.py` | PyTorch Dataset 구현 |
| `apps/ai-server/src/vlm/collator.py` | Qwen 모델 입력 변환 및 Batch 처리 |
| `scripts/vlm/validate_dataset.py` | Dataset 및 Collator 검증 |
| `requirements-vlm.txt` | VLM 관련 의존성 |

## 3. Environment

검증 환경은 다음과 같다.

| Package | Version |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.16.0+cpu |
| Torchvision | 0.29.2+cpu |
| Transformers | 5.27.1 |
| OpenCV Headless | 5.1.0.95 |
| Pillow | 13.0.0 |
| NumPy | 2.4.6 |

PyTorch 및 Torchvision은 CPU/CUDA 환경에 맞게 별도로 설치한다.

나머지 의존성은 다음 명령어로 설치한다.

```bash
python -m pip install -r requirements-vlm.txt
python -m pip check
```

Qwen3.5-4B Processor를 최초 실행 전에 다운로드한다.

```bash
python -c "from transformers import AutoProcessor; AutoProcessor.from_pretrained('Qwen/Qwen3.5-4B', trust_remote_code=False)"
```

Dataset 입력 검증에는 모델 가중치 및 GPU가 필요하지 않다.

## 4. Data Preparation

최종 정제 데이터셋 curated_balanced를 기준으로 한다.

- 전체 영상: 823개
- Train: 659개
- Validation: 82개
- Test: 82개

필요한 데이터:

- 통합 QA JSONL
- Split별 Manifest CSV
- 원본 영상 및 이미지 ZIP archives

원본 데이터는 별도로 관리하며 GitHub에 업로드하지 않는다.
로컬 환경에 맞게 데이터 경로를 지정한다.

## 5. Data Processing Pipeline

1. QA JSONL 로딩
2. 영상 단위 QA를 개별 질문-답변 샘플로 변환
3. 무효 QA 및 학습 제외 대상 필터링
4. Video QA / Image QA 구분
5. Manifest 또는 evidence 기반 미디어 경로 탐색
6. 원본 ZIP에서 영상 또는 이미지 로딩
7. 프레임 샘플링 및 RGB 변환
8. Qwen3.5-4B 입력 형식 변환
9. Batch 구성 및 labels 생성

## 6. Preprocessing

### Video QA

- 기본 16개 프레임 샘플링
- 영상 전체 구간 기반 균등 샘플링
- 필요한 경우 지정된 시각의 프레임 포함 지원
- 원본 FPS 및 프레임 인덱스 정보 유지
- RGB 변환
- 종횡비 유지 및 최대 변 길이 768px 적용

### Image QA

- BBox QA evidence 기반 근거 이미지 로딩
- RGB 변환
- 종횡비 유지 및 최대 변 길이 768px 적용

프레임 수 및 이미지 크기는 변경 가능하다.

## 7. Collator

모델 입력에 필요한 다음 항목을 생성한다.

- input_ids
- attention_mask
- mm_token_type_ids
- pixel_values (이미지 입력 시)
- image_grid_thw (이미지 입력 시)
- pixel_values_videos (영상 입력 시)
- video_grid_thw (영상 입력 시)
- labels

질문, 시각 입력 및 Padding 영역은 labels에서 -100으로
마스킹하여 답변 중심으로 학습할 수 있도록 구성한다.

Video QA와 Image QA의 혼합 Batch를 지원한다.

## 8. Usage

프로젝트 루트에서 실행한다.

아래는 Windows PowerShell 환경의 실행 예시이다.

```powershell
$env:TRAFFIC_RAW_ROOT = (Resolve-Path -LiteralPath "..\095.교통사고 영상 데이터\01.데이터").Path

python .\scripts\vlm\validate_dataset.py --qa-path ..\qa_dataset\merged_candidate\train_qa.jsonl --raw-root "$env:TRAFFIC_RAW_ROOT" --manifest-path ..\curated_balanced\train_manifest.csv
```

merged_candidate는 개발 및 검증용 임시 통합본이다.
최종 QA 데이터셋 확정 후 해당 경로를 변경한다.

## 9. Validation Results

검증 일자: 2026-12-24

### Train QA Loading

| Item | Count |
|---|---:|
| Eligible QA samples | 6526 |
| Video QA | 4547 |
| Image QA | 1979 |
| Successfully resolved media paths | 6526 |
| Failed media paths | 0 |

### Batch Validation

| Test | Result |
|---|---|
| Video only | PASS |
| Image only | PASS |
| Video + Image | PASS |
| Image + Video | PASS |
| Single video | PASS |
| Single image | PASS |

### Category Smoke Test

총 11개 QA 유형, 서로 다른 영상 11개를 대상으로
샘플 입력 형식 검증을 수행하였으며 모두 PASS하였다.

추가로 실제 QA 정답과 labels에서 복원한 답변의 일치 여부,
Padding 마스킹 및 입력 텐서 형식을 확인하였다.

## 10. Limitations and Future Work

- 최종 통합 QA 확정 후 추가 연동 검증 필요
- Visual QA는 최종 검수 전이므로 현재 학습 대상에서 제외
- 전체 미디어 디코딩 검증이 아닌 경로 전수 검사 및 표본 입력 검증 수행
- 프레임 수와 해상도는 초기 개발 설정이며 최적화된 값은 아님
- GPU 환경 및 실제 모델 학습은 미검증
- 학습 환경에 따른 Batch size 및 메모리 최적화 필요
- 반복 영상 로딩 및 전처리 효율 개선 검토


## 11. QA Dataset Integration

`scripts/qa/merge_qa.py`를 사용하여 Label QA, Visual QA,
Fault/BBox QA를 통합할 수 있다.

```powershell
python .\scripts\qa\merge_qa.py --qa-root ..\qa_dataset --output-dir ..\qa_dataset\merged_candidate
```

출력 폴더는 존재하지 않는 경로를 지정해야 한다.

### Integration Results

| Split | Videos | Total QA | Source Valid | Loader Eligible |
|---|---:|---:|---:|---:|
| Train | 659 | 9885 | 6875 | 6526 |
| Validation | 82 | 1230 | 865 | 816 |
| Test | 82 | 1230 | 867 | 818 |
| Total | 823 | 12345 | 8607 | 8160 |

- QA ID 중복 없음
- Group 단위 Split 누수 없음
- 영상별 메타데이터 불일치 없음
- 동일 입력 및 질문 기준 정답 충돌 없음

통합본은 개발용 후보 데이터셋이며 최종 확정본이 아니다.
최종 Manifest 전체 대조 및 정답의 의미적 검수는 별도로 필요하다.

Visual QA 447개는 자동 검증을 통과하였으나 최종 검수 전이므로
일반 학습용 Loader에서는 제외한다.

## 12. Additional Validation

검증 일자: 2026-12-25

### Regression Test

코드 수정 후 QA 통합 결과가 기존과 동일함을 확인하였다.
6가지 Batch 조합 테스트도 모두 통과하였다.

### Visual QA Smoke Test

| Item | Result |
|---|---|
| Unapproved Visual QA exclusion | PASS |
| Train Visual QA loading | 349/349 |
| Media path resolution | 349/349 |
| Risk factor sample validation | 3/3 PASS |
| Accident summary sample validation | 3/3 PASS |
| Required timestamp frame inclusion | PASS |
| Qwen Processor and label validation | PASS |
| Temporary test data cleanup | PASS |

Visual QA 입력 형식 검증은 별도의 임시 테스트 데이터를 사용하여
수행하였으며 원본 QA 및 학습 승인 상태는 변경하지 않았다.

기존 11개 QA 유형과 추가 2개 Visual QA 유형을 포함하여
총 13개 QA 유형의 표본 입력 형식 검증을 완료하였다.

collision_time은 현재 유효 QA가 존재하지 않아
실제 유효 샘플을 통한 검증 대상에서 제외하였다.

### Preprocessing Configuration

16개 프레임 및 최대 변 길이 768px는 입력 검증에 사용한 설정이다.
TrafficVQADataset 사용 시 num_frames 및 max_side를 지정할 수 있으며,
max_side를 지정하지 않으면 별도의 최대 변 길이 제한을 적용하지 않는다.

### Review Policy

미검수 Visual QA는 일반 Loader에서 기본적으로 제외한다.
최종 검수 후 승인된 Visual QA에는 loader_eligible: true를
명시해야 한다.

실제 모델 학습 및 GPU 환경은 아직 검증하지 않았다.