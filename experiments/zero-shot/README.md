# Qwen3.5-4B Zero-shot Baseline 평가

이 디렉터리는 저장된 Video QA / Image QA 모델 출력에 대한 평가 및 재현용 코드입니다. VLM 재로드 없이 CPU에서 실행합니다.

## 실험 조건

- 모델: Qwen/Qwen3.5-4B, FP16, NVIDIA T4, greedy decoding (do_sample=False)
- Video 입력: 8프레임, 최대 생성 토큰 256
- Train에서 QA 유형별 3개씩 Pilot 검증 후 프롬프트와 후처리를 고정
- Validation: 실험 당시 merged_candidate 버전의 82개 영상, 816개 QA (Video 570 / Image 246)
- Fine-tuning 및 Few-shot 예시 없음
- 임베딩: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2, CPU, 배치 32, 정규화 후 cosine similarity
- 최종 QA 릴리스와 실험 당시 후보 버전의 QA ID 및 정답이 동일한지 확인해야 비교 가능한 성능으로 보고할 수 있습니다.

## 실행 방법

레포 루트에서 실행합니다.

```bash
python -m pip install -r experiments/zero-shot/requirements-eval.txt
python experiments/zero-shot/evaluate_zero_shot_final.py <inference_results.jsonl 경로> --out outputs/zero-shot/evaluation_final
```

입력은 기존 실험에서 생성한 816개 JSONL 레코드입니다. 필요한 필드: qa_id, video_id, split, category, raw_output, prediction, ground_truth, status, schema_recovered, json_valid, inference_sec, peak_memory_gb. 현재 스크립트는 동일 Validation split 및 샘플 수를 검사하며, 새 데이터 분할을 평가하는 일반 추론 실행기는 아닙니다.

## 평가 기준

- strict: 서술형 JSON 스키마 복구를 적용하지 않은 기준. 기존 객체 명칭 정규화는 유지합니다.
- relaxed: 추론 시 저장된 후처리 결과를 유지합니다. 새로운 정답 기반 보정은 수행하지 않습니다.
- 사고 장소: Accuracy 및 정답 클래스 기준 Macro F1
- 객체 집합: QA별 Precision, Recall, F1 및 Exact Match의 평균. 유효하지 않은 답변은 0점으로 계산합니다.
- 객체 수 및 과실비율: 전체 정확 일치 여부와 유효한 수치 답변 기준 MAE 및 유효 개수
- 서술형: 저장된 문자열의 Exact Match, 유효 답변 쌍에 대한 평균 Cosine Similarity 및 coverage. 의미 유사도를 정답률로 해석하지 않습니다.
- JSON 유효율, answer 객체 반환율, 유효 응답률 및 답변 유보 비율은 정답률과 별도 집계합니다.

## 출력 파일

- metrics.json
- category_metrics_strict.csv
- category_metrics_relaxed.csv
- failures.jsonl
- wrong_answers_structured.jsonl
- semantic_review.jsonl (서술형 전체 검토 대상, 오답 확정 목록이 아님)

공개 레포에는 원본 영상·이미지, 라벨, 개별 QA·추론 결과, 체크포인트를 올리지 않습니다. 출력은 Git에서 제외된 outputs/ 경로 또는 접근 제한된 팀 저장소에 저장하세요. 과실비율은 모델 실험 지표이며 실제 사고의 법적 과실을 확정하지 않습니다.

## 범위 및 재현성

이 커밋은 실제 Validation 평가에 사용한 저장 출력 평가 스크립트 및 실행 안내를 포함합니다. 기존 Colab 모델 추론·데이터 로딩 노트북 자체는 포함하지 않습니다. 임베딩 버전은 모델 ID로 지정되며 라이브러리 버전 및 모델 리비전은 실험 환경에서 별도 기록해야 합니다. 동일 QA 데이터 버전과 저장 출력으로 비교하세요.
