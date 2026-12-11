"""Pilot multi-frame vision inference using Ollama."""

import base64
import json
import time
import argparse
from pathlib import Path
from urllib import request

import cv2


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "visual_qa_pilot"
MODEL = "qwen3.5:4b-q4_K_M"


def extract_frames(video_path, timestamps):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid video FPS")

    images = []

    try:
        for timestamp in timestamps:
            index = round(timestamp * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()

            if not ok:
                raise RuntimeError(f"Frame read failed: {index}")

            frame = cv2.resize(frame, (640, 360))
            ok, encoded = cv2.imencode(".jpg", frame)

            if not ok:
                raise RuntimeError("JPEG encoding failed")

            images.append({
                "frame_index": index,
                "timestamp_sec": index / fps,
                "base64": base64.b64encode(
                    encoded.tobytes()
                ).decode("ascii")
            })
    finally:
        cap.release()

    return images


def run_experiment(sample, timestamps):
    images = extract_frames(
        DATA / f"{sample}.mp4", timestamps
    )

    times = ", ".join(
        f"{item['timestamp_sec']:.2f}s"
        for item in images
    )

    prompt = (
        f"Images from one video, chronological times: {times}. "
        "Return only a compact JSON object. "
        "Use this structure: "
        '{"frames":[{"t":0,"obs":"visible evidence"}],'
        '"changes":["observable change"],'
        '"uncertainty":"unknown or brief explanation"}. '
        "Include exactly one frame entry per input image. "
        "Use the actual timestamps for t. "
        "Limit each obs to 10 words. "
        "Use at most two changes, 10 words each. "
        "Prioritize vehicles, pedestrians and relative positions. "
        "Distinguish camera motion from object motion. "
        "Do not invent events or collision times. "
        "Use null for unavailable information. "
        "No markdown or repeated explanations."
    )

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "images": [item["base64"] for item in images],
        "stream": True,
        "think": False,
        "keep_alive": 0,
        "options": {
            "num_ctx": 8192,
            "num_predict": 256,
            "temperature": 0,
            "seed": 42
        }
    }

    req = request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    print("=== MULTI-FRAME VISION TEST ===")
    print("Sample:", sample)
    print("Frames:", len(images))
    print("Timestamps:", times)
    print("Sending request...", flush=True)

    start = time.perf_counter()
    first_token = None
    chunks = []
    metadata = {}
    error = None

    try:
        with request.urlopen(req, timeout=300) as resp:
            for line in resp:
                if not line.strip():
                    continue

                data = json.loads(line)

                if data.get("error"):
                    raise RuntimeError(data["error"])

                token = data.get("response", "")

                if token:
                    if first_token is None:
                        first_token = time.perf_counter() - start
                        print(
                            "\nFirst token sec:",
                            round(first_token, 2)
                        )

                    chunks.append(token)
                    print(token, end="", flush=True)

                if data.get("done"):
                    metadata = data

    except Exception as e:
        error = repr(e)

    elapsed = time.perf_counter() - start

    passed = bool(
        metadata.get("done") and chunks and not error
    )

    result = {
        "sample_id": sample,
        "model": MODEL,
        "frame_count": len(images),
        "timestamps": [
            item["timestamp_sec"] for item in images
        ],
        "frame_indices": [
            item["frame_index"] for item in images
        ],
        "image_resolution": [640, 360],
        "prompt": prompt,
        "options": payload["options"],
        "think": False,
        "response": "".join(chunks),
        "first_token_sec": first_token,
        "elapsed_sec": elapsed,
        "metadata": metadata,
        "error": error,
        "status": "PASS" if passed else "FAIL"
    }

    output = DATA / "vlm_experiments"
    output.mkdir(exist_ok=True)

    path = output / (
        f"{sample}_structured_{len(images)}frames_"
        f"{time.time_ns()}.json"
    )

    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n\n=== RESULT ===")
    print("Elapsed sec:", round(elapsed, 2))
    print("Status:", result["status"])
    print("Done reason:", metadata.get("done_reason"))
    print("Input tokens:", metadata.get("prompt_eval_count"))
    print("Output tokens:", metadata.get("eval_count"))
    print("Error:", error)
    print("Saved:", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default="sample_01")
    parser.add_argument(
        "--times", nargs="+", type=float, required=True
    )
    args = parser.parse_args()

    run_experiment(args.sample, args.times)
