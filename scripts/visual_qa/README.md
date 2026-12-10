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
