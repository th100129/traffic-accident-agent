"""Decode ZIP-backed image and video inputs."""

import io
import math
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class VideoSample:
    frames: list[Image.Image]
    frame_indices: list[int]
    timestamps: list[float]
    fps: float
    frame_count: int


def question_timestamps(question):
    pattern = (
        r"(?<![\d.])(\d+(?:\.\d+)?)"
        r"\s*(?:초|seconds?\b|s\b)"
    )

    return tuple(
        float(t)
        for t in re.findall(pattern, question)
    )


def sample_frame_indices(
    frame_count,
    fps,
    num_frames,
    required_timestamps=(),
):
    if (
        frame_count < 1
        or num_frames < 1
        or not math.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError(
            "Invalid frame count, sample count, or FPS"
        )

    count = min(frame_count, num_frames)

    if count == 1:
        selected = {0}

    else:
        selected = {
            round(i * (frame_count - 1) / (count - 1))
            for i in range(count)
        }

    required = set()

    for timestamp in required_timestamps:
        if (
            not math.isfinite(timestamp)
            or not 0 <= timestamp <= frame_count / fps
        ):
            raise ValueError(
                f"Timestamp outside video: {timestamp}"
            )

        required.add(
            min(
                frame_count - 1,
                round(timestamp * fps),
            )
        )

    if len(required) > count:
        raise ValueError(
            "Required frames exceed sample budget"
        )

    selected.update(required)

    while len(selected) > count:
        optional = selected - required

        selected.remove(
            min(
                optional,
                key=lambda i: (
                    min(abs(i - j) for j in required),
                    i,
                ),
            )
        )

    return sorted(selected)


def prepare_image(image, max_side=None):
    image = image.convert("RGB")

    if max_side is not None:
        if max_side < 1:
            raise ValueError("max_side must be positive")

        image.thumbnail(
            (max_side, max_side),
            Image.Resampling.LANCZOS,
        )

    return image


def load_image(ref, max_side=None):
    if ref.input_type != "image":
        raise ValueError("Expected image reference")

    with zipfile.ZipFile(ref.zip_path) as archive:
        data = archive.read(ref.member)

    with Image.open(io.BytesIO(data)) as image:
        return prepare_image(image, max_side)


def load_video(
    ref,
    num_frames=16,
    max_side=None,
    required_timestamps=(),
):
    import cv2

    if ref.input_type != "video":
        raise ValueError("Expected video reference")

    with tempfile.TemporaryDirectory(
        prefix="vlm_video_"
    ) as tmp:

        path = Path(tmp) / "video.mp4"

        with zipfile.ZipFile(ref.zip_path) as archive:
            with archive.open(ref.member) as source:
                with path.open("wb") as target:
                    shutil.copyfileobj(source, target)

        cap = cv2.VideoCapture(str(path))

        try:
            if not cap.isOpened():
                raise ValueError(
                    f"Cannot open video: {ref.member}"
                )

            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            indices = sample_frame_indices(
                frame_count,
                fps,
                num_frames,
                required_timestamps,
            )

            wanted = set(indices)
            frames = []

            for index in range(indices[-1] + 1):
                if not cap.grab():
                    raise ValueError(
                        f"Video ended before frame {index}"
                    )

                if index in wanted:
                    ok, frame = cap.retrieve()

                    if not ok:
                        raise ValueError(
                            f"Cannot decode frame {index}"
                        )

                    rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB,
                    )

                    frames.append(
                        prepare_image(
                            Image.fromarray(rgb),
                            max_side,
                        )
                    )

            return VideoSample(
                frames=frames,
                frame_indices=indices,
                timestamps=[
                    index / fps for index in indices
                ],
                fps=fps,
                frame_count=frame_count,
            )

        finally:
            cap.release()