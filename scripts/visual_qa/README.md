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
