"""Extended Train-only visual QA reference annotation GUI."""

import csv
import json
import tkinter as tk

from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime

import review_collision as base


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "visual_qa_extended"
OUTPUT = DATA / "human_review"

OUTPUT.mkdir(parents=True, exist_ok=True)

with (DATA / "extended_manifest.csv").open(
    encoding="utf-8-sig"
) as f:
    rows = list(csv.DictReader(f))

MANIFEST = {
    row["sample_id"]: row for row in rows
}

if len(rows) != 20 or len(MANIFEST) != 20:
    raise ValueError("Expected 20 unique samples")

if any(row["split"] != "train" for row in rows):
    raise ValueError("Non-Train sample detected")

base.VIDEOS = sorted(DATA.glob("extended_*.mp4"))
base.OUTPUT = OUTPUT

if {p.stem for p in base.VIDEOS} != set(MANIFEST):
    raise ValueError("Video and manifest mismatch")


FIELDS = {
    "risk_factor": "Risk factor / visible evidence",
    "before": "Before the event",
    "during": "During the event",
    "after": "After the event",
    "uncertainty": "Uncertainty / unobservable details"
}


def latest_record(sample_id):
    files = sorted(
        OUTPUT.glob(sample_id + "_*.json"),
        reverse=True
    )

    for path in files:
        record = json.loads(
            path.read_text(encoding="utf-8")
        )

        if (
            record.get("sample_id") == sample_id
            and record.get("schema_version") == "2.0"
        ):
            return record

    return None


class VisualQAReviewer(base.CollisionReviewer):

    def __init__(self, root):
        self.qa_fields = {}
        self.progress = tk.StringVar(master=root)

        self.exposure = tk.StringVar(
            master=root, value="unknown"
        )

        super().__init__(root)

        self.root.title("Visual QA Reviewer v2.0")
        self.root.geometry("1500x900")
        self.root.minsize(1100, 720)

        pending = [
            i for i, path in enumerate(base.VIDEOS)
            if latest_record(path.stem) is None
        ]

        self.video_index = pending[0] if pending else 0
        self.load_video()

    def build_ui(self):
        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=12, pady=8)

        ttk.Label(
            header,
            textvariable=self.title,
            font=("Segoe UI", 15, "bold")
        ).pack(side="left")

        ttk.Label(
            header,
            textvariable=self.progress,
            font=("Segoe UI", 12)
        ).pack(side="right")

        body = ttk.Panedwindow(
            self.root, orient="horizontal"
        )
        body.pack(
            fill="both", expand=True, padx=12
        )

        left = ttk.Frame(body)
        right = ttk.Frame(body)

        body.add(left, weight=3)
        body.add(right, weight=2)

        self.video_label = tk.Label(
            left, background="black"
        )
        self.video_label.pack(
            fill="both", expand=True
        )

        ttk.Label(
            left,
            textvariable=self.status,
            font=("Consolas", 11)
        ).pack(pady=5)

        self.slider = tk.Scale(
            left,
            from_=0,
            to=149,
            orient="horizontal",
            showvalue=False,
            command=self.seek
        )
        self.slider.pack(fill="x")

        controls = ttk.Frame(left)
        controls.pack(pady=5)

        for label, action in [
            ("-1 sec", lambda: self.move(-round(self.fps))),
            ("< Frame", lambda: self.move(-1)),
            ("Play / Pause", self.toggle_play),
            ("Frame >", lambda: self.move(1)),
            ("+1 sec", lambda: self.move(round(self.fps))),
            ("Full resolution", self.show_full)
        ]:
            ttk.Button(
                controls, text=label, command=action
            ).pack(side="left", padx=2)

        marks = ttk.Frame(left)
        marks.pack(pady=6)

        for label, key in [
            ("S: Earliest contact", "start"),
            ("M: Best estimate", "middle"),
            ("E: Latest contact", "end")
        ]:
            ttk.Button(
                marks,
                text=label,
                command=lambda k=key: self.mark(k)
            ).pack(side="left", padx=3)

        ttk.Label(
            left,
            textvariable=self.mark_text,
            font=("Consolas", 10)
        ).pack(pady=5)

        ttk.Label(
            left,
            text=(
                "S/E bracket first contact, "
                "not the entire accident."
            )
        ).pack(pady=4)

        navigation = ttk.Frame(left)
        navigation.pack(pady=7)

        for label, action in [
            ("Previous", lambda: self.next_video(-1)),
            ("Reset", self.reset),
            ("Next", lambda: self.next_video(1))
        ]:
            ttk.Button(
                navigation, text=label, command=action
            ).pack(side="left", padx=4)

        verdict_box = ttk.LabelFrame(
            right, text="1. Collision verdict"
        )
        verdict_box.pack(fill="x", pady=3)

        for label, value in [
            ("1. Direct contact", "direct"),
            ("2. Indirect evidence", "indirect"),
            ("3. Undetermined", "undetermined"),
            ("4. Not observed", "not_observed")
        ]:
            ttk.Radiobutton(
                verdict_box,
                text=label,
                variable=self.verdict,
                value=value
            ).pack(anchor="w", padx=8)

        occ_box = ttk.LabelFrame(
            right, text="Occlusion"
        )
        occ_box.pack(fill="x", pady=3)

        for label, value in [
            ("Yes", "yes"),
            ("No", "no"),
            ("Unknown", "unknown")
        ]:
            ttk.Radiobutton(
                occ_box,
                text=label,
                variable=self.occlusion,
                value=value
            ).pack(side="left", padx=6)

        ttk.Label(
            right, text="Collision evidence"
        ).pack(anchor="w")

        self.notes = tk.Text(
            right, height=2, wrap="word",
            font=("Segoe UI", 10)
        )
        self.notes.pack(fill="x", pady=2)

        for key, label in FIELDS.items():
            ttk.Label(
                right, text=label
            ).pack(anchor="w")

            widget = tk.Text(
                right,
                height=2,
                wrap="word",
                font=("Segoe UI", 10)
            )
            widget.pack(fill="x", pady=2)
            self.qa_fields[key] = widget

        exposure_box = ttk.LabelFrame(
            right, text="Prior prediction exposure"
        )
        exposure_box.pack(fill="x", pady=3)

        for label, value in [
            ("No", "no"),
            ("Yes", "yes"),
            ("Unknown", "unknown")
        ]:
            ttk.Radiobutton(
                exposure_box,
                text=label,
                variable=self.exposure,
                value=value
            ).pack(side="left", padx=5)

        ttk.Label(
            right,
            text="Blank QA fields are saved as null."
        ).pack(anchor="w")

        ttk.Button(
            right,
            text="SAVE & NEXT",
            command=self.save
        ).pack(fill="x", pady=8)

    def reset_fields(self):
        super().reset_fields()

        for widget in self.qa_fields.values():
            widget.delete("1.0", "end")

        self.exposure.set("unknown")

    def load_video(self):
        super().load_video()

        record = latest_record(
            self.video_path.stem
        )

        if record is not None:
            self.marks["start"] = record.get(
                "collision_candidate_start_frame"
            )
            self.marks["middle"] = record.get(
                "estimated_collision_frame"
            )
            self.marks["end"] = record.get(
                "collision_candidate_end_frame"
            )

            self.verdict.set(record["verdict"])
            self.occlusion.set(record["occlusion"])

            self.notes.insert(
                "1.0", record.get("evidence") or ""
            )

            qa = record.get("visual_qa_reference", {})

            for key, widget in self.qa_fields.items():
                widget.insert(
                    "1.0", qa.get(key) or ""
                )

            prior = record.get("prior_model_exposure")

            self.exposure.set(
                "yes" if prior is True else
                "no" if prior is False else
                "unknown"
            )

            self.update_marks()

        self.update_progress()

    def update_progress(self):
        done = sum(
            latest_record(p.stem) is not None
            for p in base.VIDEOS
        )

        self.progress.set(
            f"Reviewed: {done}/{len(base.VIDEOS)}"
        )

    def save(self):
        self.stop_play()

        verdict = self.verdict.get()
        evidence = self.notes.get(
            "1.0", "end"
        ).strip()

        if verdict not in {
            "direct", "indirect",
            "undetermined", "not_observed"
        }:
            messagebox.showwarning(
                "Missing verdict",
                "Select a collision verdict."
            )
            return

        if not evidence:
            messagebox.showwarning(
                "Missing evidence",
                "Write collision evidence or why it is unclear."
            )
            return

        s = self.marks["start"]
        m = self.marks["middle"]
        e = self.marks["end"]

        if verdict in {"direct", "indirect"}:
            if (
                s is None
                or e is None
                or not 0 <= s <= e < self.total
            ):
                messagebox.showwarning(
                    "Invalid interval",
                    "Set valid earliest and latest frames."
                )
                return

            if m is not None and not s <= m <= e:
                messagebox.showwarning(
                    "Invalid estimate",
                    "M must be inside S/E."
                )
                return

        else:
            s = m = e = None

        exposure = self.exposure.get()

        if exposure == "unknown":
            messagebox.showwarning(
                "Exposure status",
                "Select Yes or No for prior prediction exposure."
            )
            return

        qa = {
            key: widget.get("1.0", "end").strip() or None
            for key, widget in self.qa_fields.items()
        }

        if any(value is None for value in qa.values()):
            if not messagebox.askyesno(
                "Incomplete fields",
                "Some QA fields are blank. Save them as null?"
            ):
                return

        sid = self.video_path.stem
        metadata = MANIFEST[sid]

        def seconds(frame):
            return (
                None if frame is None
                else frame / self.fps
            )

        record = {
            "schema_version": "2.0",
            "sample_id": sid,
            "video_id": metadata["video_id"],
            "group_id": metadata["group_id"],
            "category": metadata["category"],
            "viewpoint": metadata["viewpoint"],
            "split": "train",
            "fps": self.fps,
            "frame_count": self.total,
            "frame_index_base": 0,
            "verdict": verdict,
            "collision_candidate_start_frame": s,
            "estimated_collision_frame": m,
            "collision_candidate_end_frame": e,
            "collision_candidate_start_sec": seconds(s),
            "estimated_collision_sec": seconds(m),
            "collision_candidate_end_sec": seconds(e),
            "contact_visible": (
                True if verdict == "direct" else
                False if verdict == "indirect" else None
            ),
            "occlusion": self.occlusion.get(),
            "evidence": evidence,
            "visual_qa_reference": qa,
            "review_method": "human_frame_review",
            "review_status": "pending_quality_check",
            "prior_model_exposure": exposure == "yes",
            "eligible_for_training": False,
            "eligible_for_final_evaluation": False,
            "saved_at": datetime.now().astimezone().isoformat()
        }

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        path = OUTPUT / f"{sid}_{stamp}.json"

        temporary = path.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(
                record,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        temporary.replace(path)

        print("\n=== VISUAL QA REVIEW SAVED ===")
        print("Sample:", sid)
        print("Verdict:", verdict)
        print("S/M/E:", seconds(s), seconds(m), seconds(e))
        print("Prior exposure:", exposure)
        print("Saved:", path.name)
        print("Status: PASS", flush=True)

        self.update_progress()

        indices = list(
            range(self.video_index + 1, len(base.VIDEOS))
        ) + list(range(0, self.video_index))

        for index in indices:
            if latest_record(base.VIDEOS[index].stem) is None:
                self.video_index = index
                self.load_video()
                return

        messagebox.showinfo(
            "Saved",
            "Review saved. All samples have a saved record."
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = VisualQAReviewer(root)
    root.mainloop()
