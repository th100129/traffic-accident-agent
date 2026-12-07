# Traffic Accident Agent

> VLM, RAG, Agent 기반 교통사고 영상 분석 및 과실비율 추론 시스템

## 1. 프로젝트 소개

본 프로젝트는 Vision-Language Model(VLM), Retrieval-Augmented Generation(RAG), Agent를 활용하여 교통사고 영상을 분석하고, 사고 상황에 따른 과실비율과 판단 근거를 제공하는 멀티모달 AI 시스템이다.

차대보행자 교통사고 영상을 대상으로 사고 발생 여부, 사고 유형, 차량 및 보행자의 행동, 충돌 시점 등을 분석하고, 과실비율 인정기준 및 관련 자료를 기반으로 과실비율을 추론하는 것을 목표로 한다.

분석 결과는 참고용이며 법적 과실비율을 확정하지 않는다.

## 2. 핵심 기능

- 교통사고 영상 입력 및 프레임 추출
- Bounding Box 기반 데이터 전처리
- VLM 기반 사고 발생 여부 및 사고 유형 분석
- 차량 및 보행자의 행동 분석
- 충돌 시점 추정
- 사고 발생 전후 상황 분석
- RAG 기반 과실비율 관련 근거 검색
- Agent 기반 분석 및 추론 파이프라인 구축
- 과실비율 추정 및 판단 근거 제공
- 근거 부족 시 판단 보류 및 불확실성 표시
- 최종 사고 분석 리포트 생성
- 모델 및 파이프라인 성능 평가

## 3. 기술 스택

| Category | Technology | Status |
|---|---|---|
| Language | Python | 확정 |
| Deep Learning | PyTorch | 예정 |
| Computer Vision | OpenCV, NumPy | 예정 |
| Dataset | AI Hub 교통사고 영상 데이터 | 확정 |
| VLM | Qwen3.5-4B | 우선 후보 |
| Fine-tuning | Hugging Face Transformers, PEFT | 예정 |
| Embedding | TBD | 미정 |
| Vector Database | Qdrant 등 | 미정 |
| RAG | LangChain 등 | 검토 중 |
| Agent | LangGraph | 예정 |
| Backend | FastAPI | 예정 |
| Frontend | Gradio 또는 별도 웹 UI | 미정 |
| Infrastructure | Docker | 검토 중 |
| Experiment | Google Colab, Jupyter Notebook | 사용 중 |
| Collaboration | GitHub, Notion | 확정 |

## 4. 시스템 아키텍처

```mermaid
flowchart TD
    A[Traffic Accident Video] --> B[Video Preprocessing]
    B --> C[Frame Extraction]
    C --> D[VLM Accident Analysis]
    D --> E[Agent]
    E --> F[RAG Retrieval]
    F --> G[Fault Ratio Estimation]
    G --> H{Sufficient Evidence?}
    H -->|Yes| I[Fault Ratio and Evidence]
    H -->|No| J[Uncertainty and Additional Information]
    I --> K[Final Analysis Report]
    J --> K
```

### 4.1 Video Preprocessing

- 영상 프레임 추출
- 프레임 샘플링
- Bounding Box 라벨 활용
- 영상 및 이미지 데이터 정제
- 모델 입력 형식 변환

### 4.2 VLM

- 사고 발생 여부 판단
- 사고 유형 분류
- 차량 및 보행자 행동 분석
- 사고 전후 상황 분석
- 충돌 시점 추정
- 분석 결과 구조화

AI Hub에서 제공하는 Bounding Box 라벨은 학습 및 평가에 활용한다.

실제 서비스에서는 라벨이 없는 영상이 입력되므로 별도의 객체 검출 및 추적 모듈 도입 여부를 검토한다.

### 4.3 RAG

- 과실비율 인정기준 수집
- 관련 법령 및 판례 수집
- 문서 전처리 및 Chunking
- Embedding 및 Vector DB 구축
- 사고 상황 기반 관련 문서 검색
- 과실비율 판단 근거 제공

### 4.4 Agent

- VLM 분석 결과 관리
- 사고 상황에 따른 검색 질의 생성
- RAG 검색 결과 활용
- 과실비율 추론
- 판단 근거 및 불확실성 검토
- 최종 분석 리포트 생성

## 5. Repository Structure

```text
traffic-accident-agent/
├── apps/
│   ├── ai-server/
│   │   ├── main.py
│   │   └── src/
│   │       ├── api/
│   │       ├── services/
│   │       ├── schemas/
│   │       ├── core/
│   │       ├── preprocessing/
│   │       ├── vlm/
│   │       ├── rag/
│   │       ├── agent/
│   │       └── evaluation/
│   │
│   └── frontend/
│
├── packages/
│   ├── prompts/
│   └── shared-contracts/
│
├── data/
│   └── samples/
│
├── experiments/
│   ├── zero-shot/
│   ├── fine-tuning/
│   ├── ablation/
│   └── results/
│
├── configs/
├── scripts/
├── tests/
│
├── infra/
│   └── docker/
│
├── docs/
│   ├── architecture.md
│   ├── dataset.md
│   ├── vlm-pipeline.md
│   ├── rag-pipeline.md
│   ├── agent-workflow.md
│   ├── evaluation.md
│   ├── api-spec.md
│   └── meeting-notes/
│
├── .gitignore
├── .env.example
├── requirements.txt
└── README.md
```

### Directory Description

| Directory | Description |
|---|---|
| `apps/ai-server/` | AI 파이프라인 및 Backend API (통합 서버) |
| `api/` | API 엔드포인트 및 요청 처리 |
| `services/` | 비즈니스 로직 및 분석 요청 관리 |
| `schemas/` | API 요청 및 응답 스키마 |
| `core/` | 서버 환경 설정 및 공통 구성 |
| `apps/frontend/` | 사용자 인터페이스 |
| `preprocessing/` | 영상 및 Bounding Box 전처리 |
| `vlm/` | VLM 모델 로딩, 학습 및 추론 |
| `rag/` | 문서 처리, 임베딩 및 검색 |
| `agent/` | Agent 상태, 노드 및 워크플로 |
| `evaluation/` | 모델 및 시스템 평가 |
| `packages/prompts/` | 모델 및 Agent 프롬프트 관리 |
| `packages/shared-contracts/` | JSON Schema 및 API 명세 |
| `data/` | 공유 가능한 샘플 데이터 관리 |
| `experiments/zero-shot/` | 제로샷 모델 비교 실험 |
| `experiments/fine-tuning/` | 모델 파인튜닝 실험 |
| `experiments/ablation/` | 구성 요소별 비교 실험 |
| `experiments/results/` | 공유 가능한 실험 결과 및 평가 지표 |
| `configs/` | 모델 및 실험 설정 |
| `scripts/` | 전처리, 학습, 평가 실행 스크립트 |
| `tests/` | 기능 및 통합 테스트 |
| `infra/` | 인프라 및 배포 환경 |
| `docs/` | 프로젝트 기술 문서 및 회의록 |

AI와 Backend는 하나의 FastAPI 서버로 운영하며, 내부 모듈을 분리하는 모듈러 모놀리스 구조를 사용한다.

현재 구조는 목표 구조이며, 프로젝트 진행 상황에 따라 변경될 수 있다.

## 6. Dataset

- 데이터 출처: AI Hub
- 데이터셋: 교통사고 영상 데이터
- Dataset Key: 597
- 분석 대상: 차대보행자 교통사고
- 데이터 분할: Training / Validation

[AI Hub 교통사고 영상 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=597)

### 활용 데이터

| Data | Description |
|---|---|
| Video | 교통사고 원본 영상 |
| Image | 영상 기반 원천 이미지 |
| Video Annotation | 영상 관련 JSON 라벨 |
| Image Annotation | 이미지 관련 JSON 라벨 |
| Bounding Box | 객체 위치 및 관련 정보 |

### 데이터 관리 규칙

- 원본 데이터셋은 GitHub에 업로드하지 않는다.
- 각 팀원이 AI Hub에서 직접 다운로드한다.
- 데이터셋 이용 조건을 준수한다.
- 데이터셋 경로는 환경변수 또는 설정 파일로 관리한다.
- 동일한 실험 데이터 및 데이터 분할을 사용한다.
- 최종 평가 데이터는 모델 학습에 사용하지 않는다.

## 7. Model Experiments

### 7.1 Zero-shot

모델 파인튜닝 이전에 동일한 영상 및 프롬프트를 사용하여 모델별 기본 성능을 비교한다.

- Validation 데이터셋 기반 랜덤 샘플 10개
- 동일한 영상 샘플 유지
- 초기 1 FPS 프레임 샘플링
- 동일한 JSON 출력 형식
- 사고 상황 분석 및 과실비율 추론
- 추론 시간 및 GPU 메모리 사용량 비교

### 7.2 Fine-tuning

- 학습 데이터셋 구성
- 프롬프트 및 정답 응답 구성
- LoRA / QLoRA 등 학습 방식 검토
- 하이퍼파라미터 비교
- Zero-shot 모델과 Fine-tuned 모델 비교

### 7.3 Ablation Study

- 프레임 샘플링 방식별 비교
- Bounding Box 활용 여부에 따른 비교
- 프롬프트별 성능 비교
- RAG 적용 전후 비교
- Agent 적용 전후 비교

### 7.4 Experiment Logging

모든 실험은 다음 정보를 기록한다.

| Item | Description |
|---|---|
| Model | 모델명 및 버전 |
| Dataset | 사용 데이터 및 분할 정보 |
| Sample ID | 실험 영상 식별자 |
| Prompt Version | 프롬프트 버전 |
| FPS | 프레임 추출 설정 |
| Hyperparameters | 학습 및 추론 파라미터 |
| Seed | 랜덤 시드 |
| Hardware | GPU 및 실행 환경 |
| Metrics | 평가 결과 |
| Notes | 특이사항 및 개선점 |

## 8. Evaluation Metrics

| Evaluation | Metrics |
|---|---|
| Accident Detection | Accuracy, Precision, Recall, F1-score |
| Accident Classification | Accuracy, Macro F1-score |
| Collision Time Estimation | MAE |
| Structured Output | JSON Valid Rate, Schema Valid Rate |
| RAG Retrieval | Recall@K, MRR, NDCG@K |
| Fault Ratio Estimation | MAE, Evidence Consistency |
| Inference Performance | Latency, Peak VRAM, Token Usage |

각 평가 지표는 검증 가능한 정답 데이터 확보 후 적용한다.

과실비율 정답이 제공되지 않는 영상의 경우 별도의 검증된 평가 데이터셋 구성 또는 전문가 검토를 고려한다.

초기 제로샷 샘플 10개의 결과는 모델 탐색 목적으로 사용하며 최종 일반화 성능을 대표하지 않는다.

## 9. Branch Strategy

| Branch | Description |
|---|---|
| `main` | 최종 안정 버전 및 배포 |
| `dev` | 통합 개발 브랜치 |
| `feature/*` | 기능 개발 |
| `experiment/*` | 모델 학습 및 실험 |
| `fix/*` | 오류 수정 |
| `docs/*` | 문서 작성 및 수정 |
| `infra/*` | 인프라 및 배포 환경 구축 |

### Branch Workflow

```mermaid
flowchart LR
    A[feature/*] --> D[dev]
    B[experiment/*] --> D
    C[fix/*] --> D
    E[docs/*] --> D
    F[infra/*] --> D
    D --> G[Integration Test]
    G --> H[main]
```

### Branch Naming Convention

```text
feature/data-preprocessing
feature/vlm-inference
feature/rag-retrieval
feature/agent-workflow
feature/fault-ratio-estimation
feature/evaluation-metrics

experiment/vlm-qwen35-4b
experiment/vlm-fine-tuning
experiment/vlm-frame-sampling
experiment/rag-comparison

fix/json-parsing
docs/dataset
infra/docker
```

## 10. Commit Convention

| Type | Description |
|---|---|
| `feat` | 새로운 기능 추가 |
| `fix` | 버그 수정 |
| `experiment` | 모델 및 파이프라인 실험 |
| `refactor` | 코드 리팩토링 |
| `docs` | 문서 작성 및 수정 |
| `test` | 테스트 코드 작성 |
| `chore` | 기타 설정 및 환경 변경 |
| `style` | 코드 형식 수정 |

### Commit Message Examples

```text
feat: 영상 프레임 추출 기능 구현
feat: VLM 추론 파이프라인 구현
experiment: Qwen3.5-4B 제로샷 실험
experiment: 프레임 샘플링 방식 비교
fix: JSON 파싱 오류 수정
refactor: 영상 전처리 코드 모듈화
docs: 데이터셋 사용 방법 정리
chore: requirements.txt 업데이트
```

## 11. Team

| Member | Role | GitHub |
|---|---|---|
| 허태희 | AI Developer | [@th100129](https://github.com/th100129) |
| TBD | AI Developer | TBD |
| TBD | AI Developer | TBD |

### Work Areas

| Area | Tasks |
|---|---|
| Data | 데이터 분석, 전처리, 학습 데이터 구성 |
| VLM | 모델 비교, 파인튜닝, 추론 |
| RAG | 문서 수집, 임베딩, 검색 |
| Agent | 워크플로 및 추론 파이프라인 |
| Evaluation | 실험 설계, 성능 평가 |
| Backend | API 및 시스템 통합 |
| Frontend | 사용자 인터페이스 및 시연 |

모든 팀원이 데이터, 모델, RAG, Agent 파이프라인 개발 및 실험에 참여한다.

작업별 담당자를 지정하되, 고정적인 역할 분리보다는 공동 개발 및 코드 리뷰를 중심으로 진행한다.

## 12. Collaboration Rules

1. `main`과 `dev` 브랜치에 직접 push하지 않는다.
2. 작업 시작 전 최신 `dev` 브랜치를 기준으로 작업 브랜치를 생성한다.
3. 기능 개발 및 모델 실험 완료 후 Pull Request를 생성한다.
4. Pull Request의 기본 대상 브랜치는 `dev`로 설정한다.
5. 코드 변경사항은 팀원 리뷰 후 Merge한다.
6. 실험 결과 및 주요 변경사항은 Notion 또는 `docs/`에 기록한다.
7. 모델 실험 시 동일한 평가 조건을 유지한다.
8. 원본 데이터셋, 모델 가중치, API Key를 업로드하지 않는다.
9. 주요 기술적 의사결정은 팀원 간 논의 후 진행한다.
10. 불필요한 대용량 파일 및 Notebook 출력은 제거한다.

## 13. Getting Started

### 13.1 Clone Repository

```bash
git clone https://github.com/th100129/traffic-accident-agent.git
cd traffic-accident-agent
```

### 13.2 Checkout Development Branch

```bash
git checkout dev
git pull origin dev
```

### 13.3 Create Virtual Environment

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 13.4 Install Dependencies

```bash
pip install -r requirements.txt
```

### 13.5 Environment Variables

`.env.example` 파일을 참고하여 `.env` 파일을 생성한다.

실제 API Key 및 인증 정보는 GitHub에 업로드하지 않는다.

> 구체적인 패키지 버전 및 GPU 환경 설정은 모델과 개발 환경 확정 후 업데이트한다. 위 명령어는 dev 브랜치와 requirements.txt 생성 이후 사용한다.

## 14. Development Workflow

### Create Branch

```bash
git checkout dev
git pull origin dev
git checkout -b feature/feature-name
```

### Commit Changes

```bash
git add .
git commit -m "feat: 작업 내용"
```

### Push Branch

```bash
git push -u origin feature/feature-name
```

### Pull Request

GitHub에서 작업 브랜치를 `dev` 브랜치로 병합하기 위한 Pull Request를 생성한다.

팀원 코드 리뷰 및 테스트 이후 Merge한다.

## 15. Security Rules

다음 파일 및 정보는 저장소에 업로드하지 않는다.

- `.env` 파일
- API Key
- AI Hub 인증 정보
- 원본 영상 및 이미지
- 원본 데이터셋 라벨
- 개인정보가 포함된 데이터
- 모델 가중치
- 대용량 체크포인트
- 학습 중간 산출물

공유 가능한 파일은 다음과 같다.

- 소스 코드
- 프롬프트
- 모델 설정
- 실험 설정
- JSON Schema
- 비식별화된 실험 결과
- 공개 및 재배포가 허용된 샘플 데이터
- `.env.example`

## 16. Project Roadmap

### Phase 1. Project Setup

- [x] 프로젝트 주제 선정
- [x] 데이터셋 선정
- [x] 데이터셋 다운로드
- [ ] GitHub Repository 생성 및 협업 설정
- [ ] 프로젝트 디렉터리 구성
- [ ] 개발 환경 통일

### Phase 2. Data & VLM

- [x] 초기 Zero-shot 모델 비교 실험
- [ ] VLM 모델 최종 선정
- [ ] 데이터셋 구조 및 라벨 분석
- [ ] 데이터 사용 범위 확정
- [ ] Bounding Box 분석
- [ ] 영상 및 이미지 전처리
- [ ] 학습 데이터셋 구성
- [ ] VLM Fine-tuning
- [ ] 모델 성능 평가

### Phase 3. RAG

- [ ] 과실비율 인정기준 수집
- [ ] 관련 법령 및 판례 수집
- [ ] 문서 전처리
- [ ] Embedding 모델 선정
- [ ] Vector Database 구축
- [ ] Retrieval 파이프라인 구축
- [ ] 검색 성능 평가

### Phase 4. Agent

- [ ] Agent State 설계
- [ ] Agent Node 설계
- [ ] LangGraph Workflow 구축
- [ ] VLM 및 RAG 연결
- [ ] 과실비율 추론 기능 구현
- [ ] 근거 검증 및 불확실성 처리
- [ ] 최종 리포트 생성

### Phase 5. Integration

- [ ] Backend API 구축
- [ ] Frontend 구축
- [ ] 전체 파이프라인 통합
- [ ] 통합 테스트
- [ ] Ablation Study
- [ ] 최종 성능 평가

### Phase 6. Finalization

- [ ] 코드 리팩토링
- [ ] 프로젝트 문서 정리
- [ ] 시연 영상 제작
- [ ] 발표 자료 제작
- [ ] 최종 Repository 정리

## 17. References

- [AI Hub](https://www.aihub.or.kr/)
- [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Hugging Face PEFT](https://github.com/huggingface/peft)
- [LangChain](https://github.com/langchain-ai/langchain)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [Qdrant](https://github.com/qdrant/qdrant)
- [FastAPI](https://github.com/fastapi/fastapi)
- [과실비율정보포털](https://accident.knia.or.kr/)

## 18. License

TBD
