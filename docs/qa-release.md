# 합의 후 QA 릴리스 생성

export_qa_release.py는 Python 3.10 이상 표준 라이브러리로 동작한다. 기존 통합 재실행 없이 지정한 merged_candidate에서 파생본을 만든다. 이 도구는 12월 30일 72건 검수 버전에 고정돼 있다. 팀이 승인한 policy JSON, scope41.csv, visual447.csv와 은지본 5개가 필요하다. 사람 의견 및 실제 데이터는 Git에 넣지 않는다.

## 두 단계 실행

1. 담당자가 policy.template.json을 policy.json으로 별도 복사한다. 프로필, 보류 기준, 허용할 Visual ID를 합의대로 기록한다. input_sha256은 기존 5개와 검토표 두 개의 해시이며 변경하지 않는다. --out 없이 실행해 분할별 수량과 대상 ID SHA-256을 확인한다. 이 단계는 결과 파일을 쓰지 않는다.
2. 팀이 검토한 대상과 일치하면 confirmed_id_sha256에 해당 값을 붙여넣고 decision_ref에 의결 근거를 기록한다. team_approved를 true로 한다. training_ready는 별도 승인 여부에 맞춘다. 같은 옵션에 --out과 존재하지 않는 출력 경로를 추가한다. 이름이 같은 디렉터리가 있으면 중단한다. 실패로 부분 생성된 폴더는 배포하지 않고 새 경로로 재시도한다. 해시와 승인 표시는 정책 문서의 진위나 사용자 권한을 인증하지 않는다.

## 결정 필드

|키|허용값과 의미|
|---|---|
|profile|general11은 기존 일반 11종, core9는 당사자와 좌우를 추가 제외|
|holdback|none은 추가 필터 없음, direct는 직접 16건, all은 영향 41건, custom은 custom_holdback_ids의 QA ID만 보류|
|custom_holdback_ids|scope41 안에 있는 QA ID만 지정. custom 이외에는 빈 배열. 직접 판정도 보류하려면 해당 ID를 모두 포함|
|visual_approved_ids|빈 배열이면 추가 없음. 승인 문항만 qa_id 배열로 기록. 중복·범위 밖·영향 3개는 차단|
|visual_interface_ready / visual_basis|Visual을 한 건이라도 사용하면 true와 구체적 승인 근거가 필요. 사전에 B·C의 입력·파싱·평가 지원과 근거 버전 확인|
|training_ready|기본 false. 파일 발행 승인과 실제 학습 개시 승인을 구별|

## 인계 불변 조건

- 원본 823영상·12,345슬롯, 영상 경로, 질문, 답변, 근거, 그룹, 분할, is_valid를 보존한다. 변경하는 QA 필드는 loader_eligible과 merge_exclusion뿐이다. 문답 삭제나 분할 이동 없이 false인 문답을 사용 목록에서 거른다.
- source_valid는 원래 유효 수, loader_eligible은 이번 정책으로 사용 가능한 수다. JSONL 줄 수는 영상 수다. 결과 보고서에 정책, 원본 파일 해시, 출력 네 파일 해시, 분할별 수량과 전체 사용 가능 ID 해시를 남긴다. 보고서의 새 상태값 filtered_release와 새 보류 사유를 수신 코드가 허용해야 한다.
- Visual 근거 원문은 별도 파일로 관리한다. 원본 evidence=null을 유지한다. 본 도구는 승인 결정을 대신하지 않으며 영상·모델을 실행하지 않는다. 기존 검수 범위가 바뀌거나 이슈가 해소되면 새 버전의 리뷰 표·기준·입력 해시로 재검토한다.
- 혼합 정책에서 일반 수량에 더해지는 수는 승인된 Visual ID 수다. 각 ID의 원래 분할을 유지한다. 기존 프로필과 보류 정책을 확정한 후 ID 선택에 대한 기록을 보관한다.
