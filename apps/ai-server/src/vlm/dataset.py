"""PyTorch Dataset for traffic accident VQA."""

from torch.utils.data import Dataset

from vlm.qa_loader import load_qa_samples
from preprocessing.media_resolver import MediaResolver
from preprocessing.media_loader import (
    load_video,
    load_image,
    question_timestamps,
)


class TrafficVQADataset(Dataset):
    def __init__(
        self,
        qa_paths,
        raw_root,
        manifest_path,
        split="train",
        num_frames=16,
        max_side=None,
        use_question_timestamps=True,
    ):
        self.split = split
        self.num_frames = num_frames
        self.max_side = max_side
        self.use_question_timestamps = use_question_timestamps

        self.samples = load_qa_samples(
            qa_paths,
            split,
        )

        self.resolver = MediaResolver(
            raw_root=raw_root,
            manifest_path=manifest_path,
            split=split,
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        ref = self.resolver.resolve(sample)

        if sample.input_type == "video":
            timestamps = ()

            if self.use_question_timestamps:
                timestamps = question_timestamps(
                    sample.question
                )

            media = load_video(
                ref,
                num_frames=self.num_frames,
                max_side=self.max_side,
                required_timestamps=timestamps,
            )

        elif sample.input_type == "image":
            media = load_image(
                ref,
                max_side=self.max_side,
            )

        else:
            raise ValueError(
                f"Unsupported input type: {sample.input_type}"
            )

        return {
            "qa_id": sample.qa_id,
            "video_id": sample.video_id,
            "group_id": sample.group_id,
            "split": sample.split,
            "category": sample.category,
            "question": sample.question,
            "answer": sample.answer,
            "input_type": sample.input_type,
            "media": media,
        }