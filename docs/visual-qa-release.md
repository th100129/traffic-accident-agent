# Visual QA 제출 후보 · STEP 25–28

## 재현 방법

저장소 루트에서 Windows x64, Python 3.11.5 환경을 사용한다. CPU에서 OpenCV 스레드 1개로 처리하며 GPU와 모델 다운로드는 필요 없다. 전용 의존성은 `scripts/qa/requirements-visual-qa.txt`에 고정했다. 루트 requirements.txt만으로는 준비되지 않는다.

팀에서 사용한 동일한 자료를 로컬에 준비한다. 기본 데이터 루트는 저장소 옆의 `../data`이며 다른 위치라면 PowerShell 환경변수 `$env:VISUAL_QA_DATA`에 데이터 루트를 지정한다. 원본 및 정제 자료는 Git에 포함하지 않는다.

- `095.*/01.*` 아래에 매니페스트가 참조하는 영상, 프레임 이미지, 라벨 ZIP을 원래 상대 경로대로 둔다. 이 패턴에 맞는 원본 폴더는 한 개만 둔다.
- `curated_balanced/curated_balanced/`에 master_manifest.csv, refined_labels.jsonl, 각 분할(train, validation, test)의 *_manifest.csv와 *_bbox_manifest.csv를 둔다. 정확한 파일 버전은 팀 공유용 qa_validation_report.json의 input_hashes로 대조한다.
- 저장소의 scripts/qa 아래 generate_visual_qa.py, generate_label_qa.py, accident_types.py와 scripts/bbox_qa/build_bbox_qa_v2.py를 함께 사용한다. 공통 모듈이 변경되면 규칙 해시 검사에서 중단된다. 기준 트리는 7cbb0df와 567f0f5에서 동일하다.

```powershell
.\.venv\Scripts\python.exe -B scripts/qa/generate_visual_qa_release.py
```

제출용 진입점은 과거 EXP 캐시를 읽지 않는다. outputs/visual_qa_release/에 결과를 저장하며 같은 명령을 다시 실행하면 완료된 분할별 추적 파일과 영상별 특징점 검사 결과를 재사용한다. 원본 ZIP 변경은 캐시 키에 포함되지 않으므로 입력을 교체했다면 새 출력 경로를 지정한다. 예를 들어 `--out outputs/visual_qa_release_02`를 사용한다. 기존과 다른 결과 파일은 덮어쓰지 않는다.

기본 실행 후 notebooks/visual_qa_release.ipynb를 저장소 루트 또는 notebooks에서 순서대로 실행한다. 별도 출력 경로를 썼다면 첫 코드 셀의 base도 맞춘다. 노트북은 생성기가 만든 로컬 근거 및 감사 파일까지 필요하다. Git에는 셀 출력을 포함하지 않는다.

## 실험 기록

2026-12-22에 빈 출력 경로에서 전체 분할을 재생성했다. STEP 28과 JSONL, 요약, 감사표, 제외 통계, 반복 문답 목록이 바이트 단위로 일치했다. 내부 evidence.jsonl은 과거 캐시에 있던 중복 필드 pixel_check.frames가 154건에서 생략됐다. 154건 모두 evidence의 고유 프레임 번호를 정렬하면 이전 목록과 일치한다. 특징점 판정은 동일했다. 보고서의 실행 방식, 이전 캐시 입력 해시, 생성기 해시와 근거 파일 해시가 달라졌다.

|항목|기록|
|---|---|
|Model / Prompt version / Seed|규칙 기반 생성으로 모델, 프롬프트, 무작위 표본 추출을 사용하지 않음|
|Dataset / Sample ID|전체 master_manifest.csv의 video_id 823개, 667개 그룹. 개별 ID는 로컬 validation_audit.csv에서 조회|
|FPS|MP4 시간표에서 고정 프레임률과 프레임 수를 검사하고 매니페스트 프레임을 사용. 일괄 FPS 변환 없음|
|Hyperparameters|640×360 회색조 영상, 특징점 최대 50개, 양방향 광류 검사. 위험 요소는 세 관찰점의 가로 간격이 화면 폭의 4% 이내인지 검사. 전체 조건은 생성기와 보고서의 rule_sha256으로 식별|
|Hardware|Windows x64 CPU, Python 3.11.5, NumPy 2.4.6, OpenCV 5.1.0.95|
|Metrics|규칙 통과 447/2469, 유효 QA 보유 영상 379개. 의미적 정확도는 미측정|
|Notes|Train에서 고정한 규칙을 유지했다. Validation과 Test는 학습에서 제외한다.|

|분할|영상|위험 요소|부분 사고 요약|충돌 시각|합계|
|---|---:|---:|---:|---:|---:|
|Train|659|95|254|0|349|
|Validation|82|15|34|0|49|
|Test|82|13|36|0|49|

정제 라벨과 시간별 BBox를 조합하고 광류로 영상 근거를 점검했다. 화면상 근접은 실제 거리나 접촉을 확정하지 않는다. 요약은 라벨 문맥과 두 시점의 변화만 담는다. 최초 접촉을 확정할 근거가 부족해 충돌 시각은 모두 보류했다. 무효 2,022개는 answer=null, is_valid=false다.

기준 visual_qa.jsonl SHA256은 `31d0e8105de20c01fab61c1b38b8bbaca65b2eb64170ad632d258eb97c616290`이다. 생성기는 전체 JSONL 해시가 다르면 게시 전에 중단한다. 보고서의 생성기 해시와 실행 방식은 이전 연구본과 다를 수 있다.

같은 문답 11묶음 중 4묶음이 여러 분할에 걸친다. 영상 해시 중복과 그룹 누수는 없었다. STEP 23 AI 표본 검토에서 위험 요소 4개는 잠정 통과, 요약 8개는 보류였다. is_valid는 규칙 통과만 의미한다. 독립 승인 0개, 팀 검토 대기, training_ready=false 상태로 공유한다. 학습 사용 전 팀에서 반복 문답 처리, 질문 범위 및 유형별 표본 교차 검토 결과를 합의한다.
