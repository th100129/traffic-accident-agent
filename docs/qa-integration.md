# 팀원 A · 12월 23일 통합 후보 인계

> **12월 29일 갱신** · 아래 12월 23일 기록과 자동 보고서의 0/72는 생성 당시 상태다. 이후 29건을 사람이 검수해 PASS 21건, HOLD 7건, FAIL 1건을 기록했다. 미검수는 43건이다. 검수 화면은 기본 72건, `#priority26` 우선 26건, `#followup3` 후속 3건을 지원하며 같은 표본 키와 기록을 사용한다. 6개 영상의 영향 검토 대상 28건은 사람 보류·실패 8건과 파생 후보 20건이다. 독립 통합본과 merged_candidate의 유효 QA 8,607건은 내용이 일치했다. 공통본 채택과 Visual 447건의 승인 조건은 팀 협의 전이다. 9종 7,970건은 잠정안이다.

## 팀 공유 요약

667그룹 823영상에서 12,345개 슬롯 중 무효·답변 없음 3,738개를 제외한 후보 8,607개를 보존했다. 라벨 4,032개, 과실·BBox 4,128개, Visual 규칙 유효 447개다. train 659영상 6,875문답, validation 82영상 865문답, test 82영상 867문답이다. 그룹 분할 중복과 QA ID 중복은 0건이다. 사람 검수 0/72이며 training_ready=false를 유지한다. 표본은 분할·유형별 최빈 및 별개 저빈 답변을 뽑았다. 무작위 표본이 아니므로 오류율 추정에 쓰지 않는다.

## B · 읽기 계약 제안

- UTF-8 JSONL 한 줄이 영상 하나다. video_id, group_id, split, video_path는 문자열이고 qa_pairs는 배열이다. split은 파일명과 동일해야 한다. videos/{video_id}.mp4는 추출 루트 기준 논리 경로다. ZIP을 직접 읽을 때는 master_manifest의 source_zip_path와 source_file로 유일한 멤버를 찾아야 한다.
- qa_pairs 원소의 qa_id는 전역 키다. category, question, answer는 비어 있지 않은 문자열, source는 문자열 배열, is_valid는 true다. object_count는 보행자와 차량 슬롯이 있어 영상·유형만으로 조인하면 유실된다. 원본 필드는 그대로 전달하고 별도 파생 필드에 처리 결정을 기록한다.
- frame 2,472개는 object_detection, object_count, spatial_relation이다. evidence의 image_zip_path, image_file, label_zip_path, label_file, frame_number를 유지한다. ZIP 경로는 095.*/01.* 아래 상대 경로, 멤버명은 전체 경로다. 번호는 1부터 시작하고 시간은 (번호−1)/fps다. 좌표는 원본 픽셀 x,y,폭,높이이며 리사이즈·패딩에 맞춰 함께 변환한다.
- video 1,656개 중 과실 1,489개는 evidence=null이고 accident_participant 167개는 프레임 근거가 있다. 근거 유무로 모달리티를 결정하면 안 된다.
- 미지정 4,479개는 라벨 4,032개와 Visual 447개의 스키마 차이다. 팀 승인 전 unknown으로 분리한다. 합의안은 영상 입력을 파생하거나 별도 보류하는 방식이다. Visual의 여러 프레임은 visual_qa_release/evidence.jsonl을 qa_id로 조인한다. 누락·중복은 오류로 기록한다. 정답, 근거 상자, 라벨은 기본 평가 입력에서 분리한다.
- train 영상 한 건은 빈 배열이다. factor/type/fault/collision_time 적격값이 모두 0이다. BBox 5개는 no_eligible_frame, 과실 2개는 not_eligible, 나머지 8개에는 개별 제외 사유가 없다. 영상 조인 실패 증거는 없다. 영상 인덱스에는 유지하고 QA 단위 순회 시 0건으로 집계하는 안을 권한다. 가짜 답변을 채우지 않는다.

## C · 평가 시 주의점

아래는 train에서 가장 많은 답변 하나를 유형별로 고정했을 때의 정확 일치 건수다. 동률이면 기존 순서상 첫 답을 사용했다. 마지막 수치는 test에서 질문과 답변이 모두 train에 있던 건수다.

|유형|validation|test|반복 test|해석 및 보조 지표 제안|
|---|---:|---:|---:|---|
|accident_type|18/78|16/78|78|유형별 재현율과 세부 조건 오류|
|accident_place|41/82|41/81|81|횡단보도 위와 부근 혼동|
|road_environment|24/82|18/81|81|도로 구조별 성능|
|pedestrian_action|18/82|16/81|81|거리와 신호 시점별 혼동|
|vehicle_action|27/82|28/81|81|주행·회전 세부 동작|
|fault_ratio|16/74|17/75|75|양측 순서와 합계, 양쪽 동시 일치|
|fault_reasoning|18/73|16/75|75|비율과 설명 조건을 따로 평가|
|accident_participant|17/17|19/19|19|차대보행자라는 수집 범위와 역할 필터로 167/167 동일. 상수 응답으로 만점|
|object_detection|39/82|45/82|80|표현 순서 영향을 줄이는 클래스 집합 F1|
|object_count|62/164|60/161|160|두 질문을 분리해 개수 오차와 정확도 병기|
|spatial_relation|0/0|4/4|4|왼쪽 18/23, 오른쪽 5/23. 검증 점수 산출 불가|
|collision_time|0/0|0/0|0|유효 0개, 지표 미산출|
|risk_factor|0/15|1/13|3|시간 문자열로 다양성이 과대 추정될 수 있어 시각과 관계 설명을 분리|
|accident_summary|0/34|0/36|0|라벨 문구와 위치·높이 변화를 분리. 문장 전체 일치만으로는 부분 오류 구분 곤란|

좌우는 train 14대5, test 4대0이다. 제외 800건은 A/B 누락 588, 적합 프레임 없음 144, 역할 모호 56, 역할 불일치 9, 적격 프레임 없음 2, 동일 프레임 고유 쌍 없음 1이다. 화면에 각 대상이 하나이고 수평 비중첩과 폭 5% 이상 중심차를 만족하는 선택 규칙의 영향이 크다. 모집단 방향 편향이나 라벨 오류로 단정할 수 없다.

NFC·공백 정규화 후 분할 간 동일 문답 148묶음 중 유형 25, 과실 설명 24, 객체 종류 22, 보행 행동 19, 차량 행동 14, 수량 14, 환경 12, 비율 7, 장소 5, 위험 4, 당사자와 좌우 각 1이다. train과 겹치는 문답은 validation 808/865, test 818/867이다. 제한된 정답 사전과 템플릿 영향이 크다. 그룹 교차는 없지만 영상 내용의 근접 중복까지 검증한 것은 아니다. 반복 문답 삭제는 폐쇄형 과제의 평가 범위를 바꾼다. 전체 및 유형별 평균, 반복·미반복 층별 점수, 질문만 사용하는 기준선을 함께 검토한다. 동일 영상 내 문답의 상관과 수량 슬롯의 가중치에도 유의한다.

## A · 재현과 제출

### 기존 릴리스 회귀검사만 실행

회귀검사는 원본 QA와 정제 데이터, 기존 통합 후보 및 Visual 릴리스를 읽는다. 새 데이터셋을 만들지 않는다. 이 검사의 비교 대상은 A의 기본 후보이며, 필터 적용본이나 merged_candidate를 원본 QA 폴더에 넣지 않는다.

- `--root`는 `outputs/qa_integration`과 `outputs/visual_qa_release`가 있는 프로젝트 루트다. 기본값은 검사 스크립트가 있는 저장소다. 저장소가 상위 프로젝트의 `outputs` 바로 아래에 있고 자체 `outputs/qa_integration`이 없으면 상위 프로젝트를 사용한다.
- `--data`는 `qa_integration`과 `curated_balanced`를 포함하는 데이터 루트다. 생략하면 선택한 프로젝트 루트의 형제 폴더 `data`를 사용한다. 두 옵션 모두 실행 위치 기준 상대경로나 절대경로를 받는다.
- 일반 체크아웃 또는 위 구조의 Worktree 루트에서 첫 명령만 실행하면 된다. 두 번째는 `outputs/qa_integration_worktree` 안에서 두 위치를 명시하는 예시다.

~~~powershell
python scripts/qa/check_integration_release.py -v
python scripts/qa/check_integration_release.py --root ../.. --data ../../../data -v
~~~

다른 배치에서는 두 옵션의 값을 실제 경로로 바꾼다. 검사 시작 시 출력되는 Data root 아래 `qa_integration`에 `label_qa.jsonl`이 정확히 하나 있어야 한다. Regression root 아래 `outputs/qa_integration/qa_validation_report.json`과 `outputs/visual_qa_release/visual_qa.jsonl`도 확인한다. 경로를 자동 선택하는 기능은 이 회귀검사 전용이다.

### 새 환경에서 통합 후보와 검수 페이지 준비

저장소 루트에서 PowerShell을 연다. 일반 체크아웃에서는 scripts/qa, 분리된 로컬 Worktree에서는 상위 저장소 루트에서 해당 Worktree의 scripts/qa를 지정한다. 현재 디렉터리 기준으로 ../data와 outputs를 찾는다. 팀원별 원본 QA와 Visual 근거 파일은 Git에 들어 있지 않으므로 승인된 동일 릴리스를 아래 구조로 준비한다. 은지의 통합 결과 파일은 입력용 과실·BBox 세 파일을 대체하지 않는다.

통합·회귀·CSV 대조는 Python 3.10 이상 표준 라이브러리와 저장소 모듈을 사용한다. 검수 페이지 생성에만 numpy와 opencv-python(FFmpeg 지원)이 필요하다. 로컬 확인 버전은 Python 3.11.5, NumPy 2.4.6, OpenCV 5.1.0이다. 새 환경은 Python 3.11을 권한다. 예시는 새 체크아웃에서 실행하며 이미 환경이 있으면 그 Python을 사용한다.

~~~powershell
$qa = 'scripts/qa'
# 기존 분리 Worktree의 경우 위 한 줄만 다음으로 대체한다.
# $qa = 'outputs/qa_integration_worktree/scripts/qa'
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install numpy opencv-python
# 1. 기본 후보가 없는 경우에만 생성
if (-not (Test-Path -LiteralPath 'outputs/qa_integration')) {
    & $py -B -X utf8 "$qa/integrate_qa.py" --data ../data --out outputs/qa_integration
    if ($LASTEXITCODE) { throw 'integration failed' }
}
# 2. 원본과 기존 후보의 일치 여부를 메모리에서 대조
& $py -B -X utf8 "$qa/check_integration_release.py" -v
if ($LASTEXITCODE) { throw 'check inputs and release' }
# 3. 미디어와 HTML이 없을 때만 로컬 페이지 생성
if (-not (Test-Path -LiteralPath 'outputs/qa_review_local/review.html')) {
    & $py -B -X utf8 "$qa/prepare_qa_review.py"
    if ($LASTEXITCODE) { throw 'check media, ZIP paths and FFmpeg' }
}
# 4. 해당 페이지에 포함된 고정 표본만 자동 대조
& $py -B -X utf8 "$qa/audit_samples.py"
if ($LASTEXITCODE) { throw 'check frozen samples and evidence' }
~~~

예상 결과는 823영상, 유효 8,607문답, 검수 72개, 회귀검사 3개 통과다. 이미 기본 후보가 있으면 2단계만으로 재현성을 확인한다. 일부 유형만 선택한 별도 출력은 고정 릴리스 시험 대상이 아니다. 페이지의 PDF 링크는 저장소 상위에 데이터설명서 원본을 둔 배치 기준이다. 특수 검수 모드는 표본 해시와 번호에 종속된다. 브라우저 임시 기록은 프로필과 경로에 의존하므로 내보낸 JSON을 따로 보관한다. 보고서의 사람 검수 수는 통합 당시 스냅샷이다.

- ../data/curated_balanced/curated_balanced 아래 master_manifest.csv, refined_labels.jsonl, 각 분할의 {split}_manifest.csv가 필요하다. 페이지 생성에는 {split}_bbox_manifest.csv 및 ../data/095.*/01.* 아래 원본 영상·이미지·라벨 ZIP도 필요하다.
- ../data/qa_integration 하위에서 label_qa.jsonl, label_qa_summary.csv, {split}_qa.jsonl 세 파일, qa_summary.json을 각각 하나씩 찾는다. outputs/visual_qa_release의 visual_qa.jsonl, visual_qa_summary.csv와 검수용 evidence.jsonl이 필요하다. 상대 import 대상은 같은 Worktree의 기존 scripts/bbox_qa 및 scripts/qa 생성 모듈이다.
- integrate_qa는 master 조인, 공급원 스키마 검증, 유효 필터, 통계·표본 생성을 수행한다. outputs 아래 새 디렉터리만 허용한다. {split}_qa.jsonl은 후보, excluded.jsonl은 제외 사유, text_checks.jsonl은 중복 후보, answer_distribution.jsonl과 qa_dataset_summary.csv는 분포, review_samples.jsonl은 표본, qa_validation_report.json은 건수·해시다.
- prepare와 audit, 회귀검사는 현 outputs/qa_integration 기준이다. 신규 출력으로 자동 전환하지 않는다. prepare는 기존 파일과 바이트가 다르면 중단하고 audit도 다른 CSV 덮어쓰기를 거부한다. 다른 릴리스에서는 경로·고정 수량·해시와 규칙 버전부터 검토한다. 해시는 승인된 보고서와 함께 관리한다. 보고서 자체나 Visual 별도 근거 전체의 진위를 보증하지 않는다.
- 필수 키 누락과 잘못된 JSON은 예외로 중단한다. 현재 고정 수량은 같은 건수의 내용 변경을 탐지하지 못하므로 회귀검사에서 입력 해시를 비교한다. 출력 도중 실패하면 부분 파일이 남을 수 있어 새 경로에서 재시도한다. bbox 모듈의 sys.path 의존성과 검수 페이지의 고정 경로는 향후 패키지화·인자화 대상이다.
- GitHub 후보는 이 문서와 scripts/qa 아래 integrate_qa.py, prepare_qa_review.py, qa_review_template.html, audit_samples.py, check_integration_release.py다. outputs 전체, 로컬 브라우저 시험 스크립트, 원본·정제 데이터, 미디어, 판정 JSON, 환경 설정과 캐시는 제외한다. 데이터 공유 방법과 해시 공개 범위는 별도 합의한다.

## 검수와 합의

Chrome 격리 프로필에서 MP4 37개 모두 오류 4로 축소 재생으로 복귀했다. OpenCV로 5,550프레임을 디코딩했고 Chrome에서 축소 시트 370장, 근거 72회(고유 PNG 71장), BBox 켜기·끄기와 라벨 48건 표시를 확인했다. 테스트 HOLD는 임시 프로필에서만 사용했다. 임시 저장값과 내보내기 Blob을 파일로 다시 불러오는 경로를 시험했다. 실제 다운로드 폴더 쓰기는 시험하지 않았다.

review.html과 auto_checks.csv를 나란히 열고 번호를 맞춘다. 24·71번은 근거에 차량 상자가 없어 차량 동작 문구를 영상 전후와 라벨에서 별도로 확인한다. 24·25·71번은 여러 보행자 중 동일인을 추적한다. 47번은 높이 46→63%가 가림 때문인지 살핀다. 15·40·63번은 직접 관여한 차량을 구분한다. 19·44·67번은 각각 10·5·12명을 다시 센다. 22·23·45·46·69·70번은 화면상 겹침과 실제 접촉을 구별한다. 과실 문답은 PDF 원문 조건과 당사자 순서를 확인한다. 자동 대조는 생성 규칙과 메타데이터 일관성 검사다. 실제 장면·PDF 원문·자유 문장의 의미를 보증하지 않는다. 근거가 부족하면 HOLD와 시각·사유를 남기고 종료 전 JSON을 별도 저장한다.

팀은 상수형과 소표본 유형을 전체 점수에 포함할지 별도 보고할지, 미지정 입력과 빈 배열 처리, 반복 문답 층별 평가, Visual 규칙 후보 채택 조건, HOLD 재검수 책임자와 배포 기준을 결정해야 한다. 현 후보에는 적용하지 않았다.

## Notion 주간 기록 초안

12월 18일 배정된 팀원 A 통합 후속으로 기존 8,607개 후보와 72개 표본을 유지하며 로컬 검수 동선을 시험했다. 구형 원본 유형 키 누락 두 건을 수정하고 입력 이상 회귀검사를 추가했다. 표본별 근거와 확인 사항을 분리 기록했으며 규칙상 불일치는 미검출이다. 당사자 상수 응답과 좌우 테스트 편중, 분할 간 반복 문답을 정량화해 B·C 인계 기준을 정리했다. 다음 단계는 사람 검수 72건, 보류 사례 재검토와 팀의 학습·평가 범위 합의다. 저장소 제출과 외부 공유는 진행하지 않았다.
