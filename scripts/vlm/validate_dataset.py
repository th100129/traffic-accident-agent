"""Validate VLM Dataset and Qwen Collator input formats."""

import argparse
import sys
from pathlib import Path

import torch

from torch.utils.data import DataLoader, Subset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "apps" / "ai-server" / "src"),
)

from vlm.dataset import TrafficVQADataset
from vlm.collator import QwenVQACollator


def validate_batch(batch, samples, collator):
    assert batch["input_ids"].shape == batch["labels"].shape

    assert (
        batch["attention_mask"].shape
        == batch["input_ids"].shape
    )

    assert (
        batch["mm_token_type_ids"].shape
        == batch["input_ids"].shape
    )

    assert batch["input_ids"].shape[0] == len(samples)

    padding = batch["attention_mask"] == 0

    assert torch.all(batch["labels"][padding] == -100)

    visual_mask = batch["mm_token_type_ids"] != 0

    assert torch.all(batch["labels"][visual_mask] == -100)

    for i, sample in enumerate(samples):
        active = batch["labels"][i] != -100
        target = batch["labels"][i][active]

        assert active.any()

        decoded = collator.processor.tokenizer.decode(
            target,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

        assert decoded == sample.answer.strip()

        assert torch.equal(
            target,
            batch["input_ids"][i][active],
        )

    for mode, pixel_key, grid_key, processor in [
        (
            "image",
            "pixel_values",
            "image_grid_thw",
            collator.processor.image_processor,
        ),
        (
            "video",
            "pixel_values_videos",
            "video_grid_thw",
            collator.processor.video_processor,
        ),
    ]:
        expected = sum(
            s.input_type == mode for s in samples
        )

        if expected == 0:
            assert grid_key not in batch
            assert pixel_key not in batch
            continue

        assert pixel_key in batch
        assert grid_key in batch

        grid = batch[grid_key]

        assert grid.shape[0] == expected

        patch_count = int(grid.prod(dim=1).sum())

        assert batch[pixel_key].shape[0] == patch_count

        assert torch.isfinite(batch[pixel_key]).all()

        token_id = getattr(
            collator.processor,
            f"{mode}_token_id",
        )

        token_count = int(
            (batch["input_ids"] == token_id).sum()
        )

        assert token_count == (
            patch_count // processor.merge_size ** 2
        )


def main(args):
    dataset = TrafficVQADataset(
        qa_paths=[args.qa_path],
        raw_root=args.raw_root,
        manifest_path=args.manifest_path,
        split="train",
        num_frames=args.num_frames,
        max_side=args.max_side,
    )

    collator = QwenVQACollator(
        local_files_only=True
    )

    video_indices = [
        i for i, sample in enumerate(dataset.samples)
        if sample.input_type == "video"
    ]

    image_indices = [
        i for i, sample in enumerate(dataset.samples)
        if sample.input_type == "image"
    ]

    assert len(video_indices) >= 2
    assert len(image_indices) >= 2

    cases = {
        "video_only": video_indices[:2],
        "image_only": image_indices[:2],
        "video_image": [
            video_indices[0],
            image_indices[0],
        ],
        "image_video": [
            image_indices[0],
            video_indices[0],
        ],
        "single_video": [video_indices[0]],
        "single_image": [image_indices[0]],
    }

    print("=== Dataset Validation ===")
    print("Dataset size:", len(dataset))
    print("Video samples:", len(video_indices))
    print("Image samples:", len(image_indices))

    for name, indices in cases.items():
        loader = DataLoader(
            Subset(dataset, indices),
            batch_size=len(indices),
            shuffle=False,
            num_workers=0,
            collate_fn=collator,
        )

        batch = next(iter(loader))

        samples = [
            dataset.samples[i]
            for i in indices
        ]

        validate_batch(
            batch,
            samples,
            collator,
        )

        print(
            f"{name}: PASS | "
            f"input_ids={tuple(batch['input_ids'].shape)}"
        )

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--qa-path", type=Path, required=True
    )

    parser.add_argument(
        "--raw-root", type=Path, required=True
    )

    parser.add_argument(
        "--manifest-path", type=Path, required=True
    )

    parser.add_argument(
        "--num-frames", type=int, default=16
    )

    parser.add_argument(
        "--max-side", type=int, default=768
    )

    main(parser.parse_args())