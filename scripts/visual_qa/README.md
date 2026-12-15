# Visual QA Experiments

## Objective

Develop and evaluate a video-based QA generation pipeline for
traffic accident analysis.

Target QA categories:

- Collision time
- Risk factor
- Accident summary

## Dataset

- Dataset version: curated_balanced
- Total videos: 823
- Train: 659
- Validation: 82
- Test: 82
- Random seed: 42

Pilot experiments use five videos from the final training split,
with one video per accident category and distinct accident groups.

The original dataset and final splits must not be modified.

## Environment

- Python 3.11
- OpenCV
- pandas
- python-dotenv

Configure dataset paths in the local .env file.

## Usage

### Select pilot samples

python scripts/visual_qa/select_pilot_samples.py

### Inspect original annotations

python scripts/visual_qa/inspect_visual_labels.py

Outputs are stored outside the repository by default.

## Preliminary Findings

Experiment date: 2026-12-10

| Metric | Result |
| --- | ---: |
| Pilot videos | 5 |
| Total decoded frames | 750 |
| Annotated frames | 654 |
| Annotation coverage | 87.20% |
| Object A annotated frames | 253 |
| Object B annotated frames | 80 |
| Both A/B annotated frames | 20 |
| Both A/B coverage | 2.67% |
| Explicit collision time field candidates | 0 |

Four of the five pilot videos have no Object B annotations.

This may be related to camera viewpoint, but the hypothesis
requires further investigation.

Risk-related metadata fields are also empty in the five samples.

## Research Hypotheses

- H1: Frame sampling density affects collision time accuracy.
- H2: Coarse-to-fine analysis may improve inference efficiency.
- H3: BBox information may improve collision candidate localization
  when relevant object annotations are available.
- H4: Camera viewpoint may affect accident object annotation coverage.

## Evaluation Plan

- Collision time absolute error
- Candidate interval hit rate
- Inference latency
- JSON validity
- Unsupported visual claims
- Abstention rate

## Limitations

- Preliminary observations are based on five training videos.
- Original annotation coverage does not guarantee valid bounding boxes.
- Camera viewpoint code definitions require verification.
- Collision ground truth is not available in the existing labels.
- No VLM performance results have been obtained in this experiment yet.
- Raw annotations must not be treated as inference-time inputs
  unless the deployment pipeline can provide equivalent information.

## Data Management

Do not commit raw videos, images, annotation files, credentials,
model weights, or generated datasets.

Use the existing curated manifests and follow the repository
branch and pull request policy.


---

## Experiment update - 2026-12-11

### Environment

- Python 3.11.5
- Ollama qwen3.5:4b-q4_K_M
- Resolution: 640x360
- Context: 8192
- Max output tokens: 256
- Temperature: 0
- Seed: 42
- Thinking: disabled
- Keep alive: 0
- Socket timeout: 300 seconds

### Dependencies

    pip install opencv-python numpy pandas python-dotenv pillow

Tkinter and Ollama are also required.

Configure DATASET_ROOT, CURATED_ROOT and TRAIN_DATA_PATH
in the local .env file.

### Available scripts

| Script | Purpose |
|---|---|
| test_multiframe_vision.py | Multi-frame baseline |
| test_structured_vision.py | Structured prompt |
| review_collision.py | Manual review GUI |
| detect_collision.py | Collision detection |
| detect_collision_highres.py | High-resolution test |
| test_object_recognition.py | Object recognition |
| analyze_viewpoint_bbox.py | BBox coverage analysis |

### Reproduce BBox analysis

    python scripts/visual_qa/analyze_viewpoint_bbox.py

| Metric | Viewpoint 1 | Viewpoint 3 |
|---|---:|---:|
| Videos | 493 | 166 |
| Annotated videos | 492 | 165 |
| Videos with A | 485 | 165 |
| Videos with B | 5 | 164 |
| Videos with both | 4 | 163 |
| Video pair coverage | 0.8114% | 98.1928% |
| Annotated frames | 60459 | 21699 |
| Frames with both | 103 | 11760 |
| Frame pair coverage | 0.1704% | 54.1960% |

Reproduction status: PASS.

Overall pair coverage: 167/659 videos (25.34%).
Annotation coverage is not collision detection accuracy.

### Collision experiments

| Experiment | Frames | Resolution | Elapsed | Result |
|---|---:|---|---:|---|
| EXP-03A | 5 uniform | 640x360 | 93.04s | Undetermined |
| EXP-03B | 10 uniform | 640x360 | 158.67s | Undetermined |
| EXP-04A | 5 focused | 640x360 | 96.57s | Undetermined |
| EXP-04B | 5 focused | 1280x720 | 302.07s | Timeout |
| EXP-04C | 5 focused | 640x360 | 103.33s | Temporal mismatch |

### Reproduce focused diagnostic

    python scripts/visual_qa/detect_collision.py --sample sample_03 --times 4.8 5 5.266667 5.533333 5.8

### Preliminary findings

- More frames increased latency without improving detection
  in the tested case.
- Structured prompts improved response completeness.
- Valid JSON did not guarantee factual correctness.
- Focused sampling did not resolve detection failure.
- High-resolution inference exceeded the socket timeout.
- Object recognition failed to represent visible changes.
- BBox pair coverage differs by camera viewpoint.

### Limitations

- Exploratory Train-only experiments.
- Human-reviewed timestamps remain provisional.
- Focused sampling is an oracle-guided diagnostic.
- Local quantized model differs from the original HF model.
- Timeout does not establish low accuracy.
- Latency measurements are single observations.
- Raw-label analysis and integrity checks are not fully
  packaged as reproducible scripts.
- Raw data and experiment outputs remain outside Git.

### Next steps

- Ego-vehicle and viewpoint-aware prompts.
- ROI-based recognition diagnostics.
- Automatic candidate interval search.
- Coarse-to-fine collision analysis.
- Timestamp and hallucination evaluation.
- Risk factor and accident summary generation.
- Final visual QA generation and validation.

Final QA files are not yet approved for training.


---

## Integrated research update - 2026-12-15

This section updates the historical findings above.
Earlier experiment records are preserved unchanged.

### Dataset integrity

- Retained videos: 823
- Accident groups: 667
- Train / Validation / Test: 659 / 82 / 82
- Target Visual QA categories: 3
- Total QA slots: 2469
- Original video IDs, group IDs and splits preserved
- Manifest and refined-label consistency checks passed
- No cross-split accident group duplication detected

All exploratory model experiments were restricted to Train.

### Collision time research

EXP-06D uses stabilized local motion as an auxiliary
candidate proposal method, not collision ground truth.

| Metric | EXP-06A | EXP-06D |
|---|---:|---:|
| Top-1 most-likely reference hit | 0/11 | 0/11 |
| Top-3 most-likely reference hit | 4/11 | 5/11 |
| Top-3 reference interval overlap | 7/14 | 7/14 |
| Mean nearest interval distance | 0.791s | 0.145s |
| Mean candidate search time | 2.022s | 2.938s |

The references are provisional. Candidate search improvements
do not establish accurate collision timestamp prediction.

| Experiment | Structural result | Decision |
|---|---|---|
| EXP-07A | 20/20 | Retain exploratory baseline |
| EXP-07B | 19/20 | Comparison only |
| EXP-08A | 11/12 combined | Not adopted |
| EXP-08B | Preflight only | No model conclusion |

EXP-07 produced 40 API responses and 39 unified structural
passes. None of the three predicted collision points matched
the corresponding provisional reference intervals.

Unknown or unsupported collision times remain null.

### Risk factor research

EXP-09A is retained as the exploratory video-only baseline.
EXP-09B is retained for comparison.

Both experiments produced six structurally valid responses.

Provisional comparative semantic assessment:

| Metric | EXP-09A | EXP-09B |
|---|---:|---:|
| Generated factors | 18 | 18 |
| Supported | 2 | 2 |
| Contradicted | 6 | 6 |
| Uncertain | 9 | 10 |
| Not relevant | 1 | 0 |

These are provisional reviewer judgments, not independently
validated accuracy or hallucination rates.

Only independently verified and relevant factors may
be retained in final answers.

### Accident summary research

EXP-10A: video-only baseline.
EXP-10B: label-assisted comparison.

The label-assisted approach was not adopted as the default.

The summary schema separates before, during and after
phases, with timestamped visual evidence and abstention.

The reduced-context experiment completed five paired samples.
The sixth pair was interrupted by a memory safety stop.

| Metric | EXP-10A | EXP-10B |
|---|---:|---:|
| Completed paired samples | 5 | 5 |
| Generated claims | 7 | 6 |
| Provisionally supported | 5 | 4 |
| Uncertain | 2 | 2 |
| Populated phases | 1/3 | 1/3 |

The semantic judgments were carried forward from earlier
review context, not established by a fresh independent
inspection of all contact sheets.

One EXP-10A motion claim has a single-frame evidence
citation and requires additional consistency review.

These results do not establish reliable full-event
summarization or a benefit from label assistance.

### Runtime and hardware

The local Ollama quantized model is not identical to the
team's original Hugging Face model.

An exploratory GPU comparison showed lower inference
latency, but repeated memory safety stops prevented
establishing stable long-running batch operation.

The reduced-context setting is exploratory.
Do not restart GPU batch inference based on these results.

### Visual QA generator

Entry point:

    scripts/qa/generate_visual_qa.py

Schema-only dry run:

    python scripts/qa/generate_visual_qa.py --dry-run --output-dir ../data/visual_qa_output/new_dry_run

Export preview:

    python scripts/qa/generate_visual_qa.py --export --output-dir ../data/visual_qa_output/new_preview

Implemented and tested:

- Manifest loading and split preservation
- Three-category QA schema generation
- Shared frame extraction adapter
- Mock candidate generation
- Train-only candidate batch execution
- Batch limit and resume behavior
- API failure handling without automatic retry
- Reviewed-answer import with candidate artifact hashes
- Null-answer protection
- JSONL export and CSV statistics
- Manifest/refined-label consistency checks

The candidate batch and review import functions were tested
using synthetic fixtures, not real production batches.

### Team schema compatibility

The record structure and QA ID convention follow the
existing label QA generator.

QA ID:

    {video_id}_{category}_01

The question language, source vocabulary, video path
convention and collision answer format remain provisional.

Category-specific eligibility enforcement is incomplete.
The absence of collision ground truth must not be bypassed
by treating model predictions as verified answers.

### Quality and review policy

- Structural validity does not establish factual accuracy.
- Unknown or unverified answers remain null and invalid.
- Do not infer unsupported actions, risks or collision times.
- Require independent review of accepted visual evidence.
- Preserve only supported and relevant claims.
- Research and prompt tuning must remain Train-only.

Review import currently trusts reviewer attestations.
Reviewer identity is not authenticated, and individual
answer claims are not automatically matched to candidate
evidence.

A failed candidate artifact can currently be skipped during
resume. Artifact provenance and resume behavior require
additional production hardening.

### Deliverable status

| Deliverable | Status |
|---|---|
| generate_visual_qa.py | Prototype implemented |
| collision_time_experiment.ipynb | Retrospective research notebook |
| visual_qa_preview.jsonl | Schema-validated preview |
| visual_qa_preview_summary.csv | Preview statistics |
| visual_qa.jsonl | Pending verified dataset |
| visual_qa_summary.csv | Pending verified dataset |

Current export preview:

- Videos: 823
- QA slots: 2469
- Verified answers: 0
- Training ready: NO
- Final evaluation ready: NO

### Remaining production requirements

- Real-response validator integration tests
- Resource monitoring and safe batch execution
- Candidate provenance and resume hardening
- Category-specific QA eligibility enforcement
- Team schema and answer format confirmation
- Actual full-dataset candidate generation
- Independent semantic and temporal review
- Validation/test generation after policy freeze
- Final QA integration and cross-review

The current preview must not be used as training data.
Raw data, private references and generated datasets
must remain outside Git.
