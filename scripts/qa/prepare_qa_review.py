"""Build an offline review page from the selected samples, without changing source data."""
import csv
import hashlib
import json
import math
import zipfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

DATA = Path("../data").resolve()
CUR = DATA / "curated_balanced/curated_balanced"
RAW, = [p.resolve() for p in DATA.glob("095.*/01.*") if p.is_dir()]
OUT = Path("outputs/qa_review_local")
SAMPLE = Path("outputs/qa_integration/review_samples.jsonl")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix == ".csv":
            yield from csv.DictReader(stream)
        else:
            for line in stream:
                yield json.loads(line)


def put(name, data):
    path = OUT / name
    if path.exists():
        check(path.read_bytes() == data, "Different file exists: " + name)
    else:
        with path.open("xb") as f:
            f.write(data)


def make_media(data, index):
    mp4 = f"media/v{index}.mp4"
    put(mp4, data)
    cap = cv2.VideoCapture(str(OUT/mp4), cv2.CAP_FFMPEG)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        check(cap.isOpened() and total > 0 and math.isfinite(fps) and fps > 0, mp4)
        sheets = []
        # 4 x 4 thumbnails per sheet for frame stepping on browsers without MPEG-4 Part 2.
        for start in range(0, total, 16):
            sheet = np.zeros((360*4, 640*4, 3), dtype=np.uint8)
            for j in range(min(16, total-start)):
                ok, frame = cap.read()
                check(ok, mp4)
                y, x = (j//4)*360, (j%4)*640
                sheet[y:y+360,x:x+640] = cv2.resize(frame, (640,360), interpolation=cv2.INTER_AREA)
            name = f"media/v{index}_{start//16}.jpg"
            ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
            check(ok, name)
            put(name, buf.tobytes())
            sheets.append(name)
        return dict(mp4=mp4, fps=fps, total=total, sheets=sheets)
    finally:
        cap.release()


def main():
    samples = list(rows(SAMPLE))
    ids = {q["qa_id"] for q in samples}
    videos = sorted({q["video_id"] for q in samples})
    master = {r["video_id"]:r for r in rows(CUR/"master_manifest.csv") if r["video_id"] in videos}
    refined = {r["video_id"]:r for r in rows(CUR/"refined_labels.jsonl") if r["video_id"] in videos}
    vis = {r["qa_id"]:r for r in rows(Path("outputs/visual_qa_release/evidence.jsonl")) if r["qa_id"] in ids}
    wanted = set()
    for q in samples:
        v = q["video_id"]
        check(q["group_id"] == refined[v]["group_id"] == master[v]["group_id"] and
              q["split"] == refined[v]["split"] == master[v]["final_split"], v)
        if q.get("evidence"):
            numbers = [q["evidence"]["frame_number"]]
        elif "bbox" in q["source"]:
            numbers = [e["frame"] for e in vis[q["qa_id"]]["evidence"]]
        else:
            numbers = []
        q["frames"] = list(dict.fromkeys(numbers))
        wanted.update((v,n) for n in numbers)
    frames = {}
    for split in {q["split"] for q in samples}:
        for r in rows(CUR/f"{split}_bbox_manifest.csv"):
            if r["video_id"] not in videos:
                continue
            k = r["video_id"], int(r["frame_number"])
            if k in wanted:
                check(k not in frames and r["final_split"] == master[k[0]]["final_split"], k)
                frames[k] = r
    check(wanted == frames.keys(), "missing frames")
    (OUT/"media").mkdir(parents=True, exist_ok=True)
    media = {}
    with ExitStack() as stack:
        archives = {}

        def archive(name):
            p = (RAW/name).resolve()
            check(p.is_relative_to(RAW), "invalid archive")
            if p not in archives:
                archives[p] = stack.enter_context(zipfile.ZipFile(p))
            return archives[p]

        for i,v in enumerate(videos):
            r = master[v]
            z = archive(r["source_zip_path"])
            member, = [k for k in z.namelist() if Path(k).name == r["source_file"]]
            m = make_media(z.read(member), i)
            original = json.loads(archive(r["label_zip_path"]).read(r["label_file"]))["video"]
            fields = ("traffic_accident_type","accident_negligence_rateA","accident_negligence_rateB",
                      "accident_place","accident_place_feature","vehicle_a_progress_info",
                      "vehicle_b_progress_info","additional_elements","violation_factor")
            type_key = refined[v]["label_source"]["type_source"]
            if type_key == "accident_type":
                check(type_key in original, v)
                fields += (type_key,)
            m.update(original={k:original.get(k) for k in fields}, refined=refined[v], frames={})
            media[v] = m
            print(i+1, "/", len(videos), flush=True)

        for i,((v,n),r) in enumerate(sorted(frames.items())):
            a = json.loads(archive(r["label_zip_path"]).read(r["label_file"]))
            check(int(a["sequence_frame_number"]) == n and Path(a["video_file_name"]).stem == v and
                  Path(r["source_file"]).name == a["file_name"], (v,n))
            raw = archive(r["source_zip_path"]).read(r["source_file"])
            img = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            check(img is not None and list(img.shape[:2]) == [a["height"],a["width"]], (v,n))
            name = f"media/f{i}.png"
            check(raw.startswith(b"\x89PNG"), name)
            put(name,raw)
            media[v]["frames"][n] = dict(image=name, objects=a["objects"])
        for q in samples:
            if q.get("evidence"):
                e = q["evidence"]
                r = frames[q["video_id"],e["frame_number"]]
                check(all(e[k] == r[src] for k,src in zip(
                    ("image_zip_path","image_file","label_zip_path","label_file"),
                    ("source_zip_path","source_file","label_zip_path","label_file"))), q["qa_id"])
    payload = dict(samples=samples, media=media, key=hashlib.sha256(SAMPLE.read_bytes()).hexdigest())
    text = json.dumps(payload,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    template = Path(__file__).with_name("qa_review_template.html").read_text(encoding="utf8")
    put("review.html",template.replace("__PAYLOAD__",text).encode())
    print("Ready",len(samples),len(media),len(frames))


if __name__ == "__main__":
    main()
