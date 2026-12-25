"""Multimodal supervised fine-tuning collator for Qwen."""

import numpy as np
import torch

from transformers import AutoProcessor
from transformers.video_utils import VideoMetadata


class QwenVQACollator:
    def __init__(
        self,
        model_id="Qwen/Qwen3.5-4B",
        local_files_only=False,
    ):
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=False,
            local_files_only=local_files_only,
        )

        self.processor.tokenizer.padding_side = "right"

    def _build_messages(self, item):
        user_message = {
            "role": "user",
            "content": [
                {"type": item["input_type"]},
                {
                    "type": "text",
                    "text": item["question"],
                },
            ],
        }

        assistant_message = {
            "role": "assistant",
            "content": item["answer"],
        }

        return [user_message], [
            user_message,
            assistant_message,
        ]

    def _encode(self, texts, images, videos, video_info):
        kwargs = {
            "text": texts,
            "padding": True,
            "add_special_tokens": False,
            "return_tensors": "pt",
        }

        if images:
            kwargs["images"] = images

        if videos:
            kwargs["videos"] = videos

            kwargs["video_metadata"] = [
                VideoMetadata(
                    total_num_frames=v.frame_count,
                    fps=v.fps,
                    duration=v.frame_count / v.fps,
                    frames_indices=list(v.frame_indices),
                )
                for v in video_info
            ]

            kwargs["do_sample_frames"] = False
            kwargs["cap_pixels_per_frame"] = True

        return self.processor(**kwargs)

    def __call__(self, items):
        if not items:
            raise ValueError("Empty batch")

        images = []
        videos = []
        video_info = []

        prompt_texts = []
        full_texts = []

        for item in items:
            prompt, full = self._build_messages(item)

            prompt_text = self.processor.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            full_text = self.processor.apply_chat_template(
                full,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )

            if not full_text.startswith(prompt_text):
                raise ValueError(
                    f"Chat template mismatch: {item['qa_id']}"
                )

            prompt_texts.append(prompt_text)
            full_texts.append(full_text)

            if item["input_type"] == "image":
                images.append(item["media"])

            elif item["input_type"] == "video":
                media = item["media"]

                frames = np.stack([
                    np.asarray(frame)
                    for frame in media.frames
                ])

                video = (
                    torch.from_numpy(frames)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )

                videos.append(video)
                video_info.append(media)

            else:
                raise ValueError(
                    f"Unsupported input type: "
                    f"{item['input_type']}"
                )

        full_inputs = self._encode(
            full_texts,
            images,
            videos,
            video_info,
        )

        prompt_inputs = self._encode(
            prompt_texts,
            images,
            videos,
            video_info,
        )

        labels = torch.full_like(
            full_inputs["input_ids"],
            -100,
        )

        end_token_id = (
            self.processor.tokenizer.convert_tokens_to_ids(
                "<|im_end|>"
            )
        )

        for i, item in enumerate(items):
            prompt_len = int(
                prompt_inputs["attention_mask"][i].sum()
            )

            full_len = int(
                full_inputs["attention_mask"][i].sum()
            )

            prompt_ids = prompt_inputs[
                "input_ids"
            ][i, :prompt_len]

            full_ids = full_inputs[
                "input_ids"
            ][i, :full_len]

            if prompt_len >= full_len:
                raise ValueError(
                    f"No answer tokens: {item['qa_id']}"
                )

            if not torch.equal(
                prompt_ids,
                full_ids[:prompt_len],
            ):
                raise ValueError(
                    f"Prompt token mismatch: {item['qa_id']}"
                )

            answer_ids = full_ids[prompt_len:]

            end_positions = (
                answer_ids == end_token_id
            ).nonzero(as_tuple=True)[0]

            if len(end_positions) != 1:
                raise ValueError(
                    f"Invalid answer ending: {item['qa_id']}"
                )

            end = prompt_len + int(end_positions[0]) + 1

            if end <= prompt_len + 1:
                raise ValueError(
                    f"Empty answer: {item['qa_id']}"
                )

            labels[i, prompt_len:end] = (
                full_inputs["input_ids"][i, prompt_len:end]
            )

        labels[
            full_inputs["attention_mask"] == 0
        ] = -100

        batch = dict(full_inputs)

        batch.pop("video_metadata", None)

        batch["labels"] = labels

        return batch