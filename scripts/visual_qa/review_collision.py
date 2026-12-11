"""Independent human collision-frame annotation tool."""

import cv2
import csv
import json
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime

from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "visual_qa_pilot"
OUTPUT = DATA / "human_review"
OUTPUT.mkdir(parents=True, exist_ok=True)

VIDEOS = sorted(DATA.glob("sample_*.mp4"))

if not VIDEOS:
    raise RuntimeError("No pilot videos found")


class CollisionReviewer:

    def __init__(self, root):
        self.root = root
        self.root.title("Collision Frame Reviewer v1.0")
        self.root.geometry("1150x900")
        self.root.minsize(850, 650)

        self.video_index = min(1, len(VIDEOS) - 1)
        self.cap = None
        self.frame_index = 0
        self.playing = False
        self.timer = None
        self.full_frame = None

        self.marks = {
            "start": None,
            "middle": None,
            "end": None
        }

        self.verdict = tk.StringVar(value="")
        self.occlusion = tk.StringVar(value="unknown")
        self.status = tk.StringVar()
        self.title = tk.StringVar()
        self.mark_text = tk.StringVar()

        self.build_ui()
        self.bind_keys()
        self.load_video()

    def build_ui(self):
        ttk.Label(
            self.root,
            textvariable=self.title,
            font=("Segoe UI", 17, "bold")
        ).pack(pady=8)

        self.video_label = tk.Label(
            self.root, background="black"
        )
        self.video_label.pack(
            fill="both", expand=True, padx=12
        )

        ttk.Label(
            self.root,
            textvariable=self.status,
            font=("Consolas", 12)
        ).pack(pady=5)

        self.slider = tk.Scale(
            self.root,
            from_=0, to=149,
            orient="horizontal",
            showvalue=False,
            command=self.seek
        )
        self.slider.pack(fill="x", padx=15)

        controls = ttk.Frame(self.root)
        controls.pack(pady=5)

        buttons = [
            ("-1 sec", lambda: self.move(-round(self.fps))),
            ("< Frame", lambda: self.move(-1)),
            ("Play / Pause", self.toggle_play),
            ("Frame >", lambda: self.move(1)),
            ("+1 sec", lambda: self.move(round(self.fps))),
            ("Full resolution", self.show_full)
        ]

        for label, action in buttons:
            ttk.Button(
                controls, text=label, command=action
            ).pack(side="left", padx=3)

        marks = ttk.Frame(self.root)
        marks.pack(pady=6)

        for label, key in [
            ("S: Set Start", "start"),
            ("M: Set Estimate", "middle"),
            ("E: Set End", "end")
        ]:
            ttk.Button(
                marks,
                text=label,
                command=lambda k=key: self.mark(k)
            ).pack(side="left", padx=5)

        ttk.Label(
            self.root,
            textvariable=self.mark_text,
            font=("Consolas", 11)
        ).pack(pady=5)

        verdict_box = ttk.LabelFrame(
            self.root, text="Collision verdict"
        )
        verdict_box.pack(fill="x", padx=12, pady=4)

        for label, value in [
            ("1. Direct contact", "direct"),
            ("2. Indirect evidence", "indirect"),
            ("3. Undetermined", "undetermined"),
            ("4. No collision observed", "not_observed")
        ]:
            ttk.Radiobutton(
                verdict_box,
                text=label,
                variable=self.verdict,
                value=value
            ).pack(side="left", padx=8, pady=6)

        occ_box = ttk.LabelFrame(
            self.root, text="Occlusion"
        )
        occ_box.pack(fill="x", padx=12, pady=4)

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
            ).pack(side="left", padx=10, pady=4)

        ttk.Label(
            self.root,
            text="Evidence / Review notes"
        ).pack(anchor="w", padx=15)

        self.notes = tk.Text(
            self.root, height=3, font=("Segoe UI", 10)
        )
        self.notes.pack(fill="x", padx=12)

        bottom = ttk.Frame(self.root)
        bottom.pack(pady=8)

        for label, action in [
            ("Previous video", lambda: self.next_video(-1)),
            ("Reset", self.reset),
            ("SAVE REVIEW", self.save),
            ("Next video", lambda: self.next_video(1))
        ]:
            ttk.Button(
                bottom, text=label, command=action
            ).pack(side="left", padx=6)

    def bind_keys(self):
        keys = {
            "space": self.toggle_play,
            "Left": lambda: self.move(-1),
            "Right": lambda: self.move(1),
            "a": lambda: self.move(-round(self.fps)),
            "d": lambda: self.move(round(self.fps)),
            "s": lambda: self.mark("start"),
            "m": lambda: self.mark("middle"),
            "e": lambda: self.mark("end"),
            "1": lambda: self.verdict.set("direct"),
            "2": lambda: self.verdict.set("indirect"),
            "3": lambda: self.verdict.set("undetermined"),
            "4": lambda: self.verdict.set("not_observed"),
            "Return": self.save,
            "n": lambda: self.next_video(1),
            "r": self.reset
        }

        def handler(event):
            if isinstance(event.widget, tk.Text):
                return

            key = event.keysym
            if key in keys:
                keys[key]()
                return "break"

        self.root.bind("<KeyPress>", handler)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def load_video(self):
        self.stop_play()

        if self.cap is not None:
            self.cap.release()

        self.video_path = VIDEOS[self.video_index]
        self.cap = cv2.VideoCapture(str(self.video_path))

        if not self.cap.isOpened():
            raise RuntimeError("Cannot open video")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total = int(
            self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if self.fps <= 0 or self.total <= 0:
            raise RuntimeError("Invalid video metadata")

        self.title.set(
            f"{self.video_path.stem} | "
            f"{self.video_index + 1}/{len(VIDEOS)} | "
            f"{self.fps:.2f} FPS"
        )

        self.slider.configure(to=self.total - 1)
        self.reset_fields()
        self.show_frame(0)

    def reset_fields(self):
        for key in self.marks:
            self.marks[key] = None

        self.verdict.set("")
        self.occlusion.set("unknown")
        self.notes.delete("1.0", "end")
        self.update_marks()

    def reset(self):
        self.stop_play()

        if messagebox.askyesno(
            "Reset", "Clear current unsaved annotation?"
        ):
            self.reset_fields()

    def show_frame(self, index):
        index = max(0, min(self.total - 1, int(index)))

        pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

        if pos != index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)

        ok, frame = self.cap.read()

        if not ok:
            self.stop_play()
            messagebox.showerror(
                "Error", f"Cannot read frame {index}"
            )
            return

        self.frame_index = index
        self.full_frame = frame

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        width = max(640, self.video_label.winfo_width())
        height = max(280, self.video_label.winfo_height())

        image.thumbnail((min(width, 1120), min(height, 540)))

        self.photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self.photo)

        self.slider.configure(command="")
        self.slider.set(index)
        self.slider.configure(command=self.seek)

        self.status.set(
            f"Frame {index:03d}/{self.total - 1:03d}"
            f"    Time: {index / self.fps:.3f}s"
            f" / {self.total / self.fps:.3f}s"
        )

    def seek(self, value):
        self.stop_play()
        self.show_frame(int(float(value)))

    def move(self, delta):
        self.stop_play()
        self.show_frame(self.frame_index + delta)

    def toggle_play(self):
        if self.playing:
            self.stop_play()
        else:
            if self.frame_index >= self.total - 1:
                self.show_frame(0)

            self.playing = True
            self.play_step()

    def play_step(self):
        self.timer = None

        if not self.playing:
            return

        if self.frame_index >= self.total - 1:
            self.stop_play()
            return

        self.show_frame(self.frame_index + 1)

        if self.playing:
            self.timer = self.root.after(
                max(1, round(1000 / self.fps)),
                self.play_step
            )

    def stop_play(self):
        self.playing = False

        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def show_full(self):
        self.stop_play()

        if self.full_frame is None:
            return

        window = tk.Toplevel(self.root)
        window.title(
            f"Original frame {self.frame_index:03d}"
        )
        window.geometry("1100x700")

        canvas = tk.Canvas(window)
        xbar = ttk.Scrollbar(
            window, orient="horizontal",
            command=canvas.xview
        )
        ybar = ttk.Scrollbar(
            window, orient="vertical",
            command=canvas.yview
        )

        canvas.configure(
            xscrollcommand=xbar.set,
            yscrollcommand=ybar.set
        )

        xbar.pack(side="bottom", fill="x")
        ybar.pack(side="right", fill="y")
        canvas.pack(fill="both", expand=True)

        image = Image.fromarray(
            cv2.cvtColor(
                self.full_frame, cv2.COLOR_BGR2RGB
            )
        )

        canvas.photo = ImageTk.PhotoImage(image)
        canvas.create_image(
            0, 0, image=canvas.photo, anchor="nw"
        )
        canvas.configure(
            scrollregion=(0, 0, image.width, image.height)
        )

    def mark(self, key):
        self.stop_play()
        self.marks[key] = self.frame_index
        self.update_marks()

    def update_marks(self):
        parts = []

        for key, value in self.marks.items():
            text = (
                "--" if value is None
                else f"F{value:03d} ({value/self.fps:.3f}s)"
            )
            parts.append(f"{key.upper()}: {text}")

        self.mark_text.set("   |   ".join(parts))

    def next_video(self, delta):
        self.stop_play()

        index = self.video_index + delta

        if index < 0 or index >= len(VIDEOS):
            messagebox.showinfo(
                "Notice", "No more videos in this direction."
            )
            return

        if messagebox.askyesno(
            "Switch video",
            "Switch video? Unsaved annotations will be lost."
        ):
            self.video_index = index
            self.load_video()

    def save(self):
        self.stop_play()

        verdict = self.verdict.get()
        s = self.marks["start"]
        m = self.marks["middle"]
        e = self.marks["end"]
        notes = self.notes.get("1.0", "end").strip()

        if not verdict:
            messagebox.showwarning(
                "Missing verdict", "Select a collision verdict."
            )
            return

        if not notes:
            messagebox.showwarning(
                "Missing evidence", "Write review evidence."
            )
            return

        if verdict in ("direct", "indirect"):
            if s is None or e is None or s > e:
                messagebox.showwarning(
                    "Invalid interval",
                    "Set valid start and end frames."
                )
                return

            if m is not None and not s <= m <= e:
                messagebox.showwarning(
                    "Invalid estimate",
                    "Estimate must be inside the interval."
                )
                return

        else:
            s = m = e = None

        def seconds(frame):
            return None if frame is None else frame / self.fps

        sample_id = self.video_path.stem

        record = {
            "schema_version": "1.0",
            "sample_id": sample_id,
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
            "evidence": notes,
            "review_method": "human_frame_review",
            "review_status": "pending_quality_check",
            "prior_model_exposure": (
                True if sample_id == "sample_01" else None
            ),
            "eligible_for_final_evaluation": False,
            "eligible_for_training": False,
            "saved_at": datetime.now().astimezone().isoformat()
        }

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = OUTPUT / f"{sample_id}_{stamp}.json"

        path.write_text(
            json.dumps(
                record, ensure_ascii=False, indent=2
            ),
            encoding="utf-8"
        )

        print("\n=== HUMAN REVIEW SAVED ===", flush=True)
        print(json.dumps(record, ensure_ascii=True, indent=2))
        print("Saved:", path, flush=True)
        print("Status: PASS", flush=True)

        messagebox.showinfo(
            "Saved", f"Review saved:\n{path.name}"
        )

    def close(self):
        self.stop_play()

        if self.cap is not None:
            self.cap.release()

        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = CollisionReviewer(root)
    root.mainloop()
