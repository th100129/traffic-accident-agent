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
    "risk_factor": "위험 요소 - 실제로 관찰되는 위험 요인",
    "before": "사고 발생 전 - 차량과 보행자의 행동",
    "during": "사고 발생 과정 - 접근 및 접촉 상황",
    "after": "사고 발생 후 - 정차 및 자세 변화",
    "uncertainty": "판단이 어려운 정보 - 가려짐, 화질 등"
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

        self.root.title("교통사고 영상 통합 검수 프로그램")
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
        right_shell = ttk.Frame(body)

        body.add(left, weight=3)
        body.add(right_shell, weight=2)

        canvas = tk.Canvas(
            right_shell,
            highlightthickness=0
        )

        scroll = ttk.Scrollbar(
            right_shell,
            orient="vertical",
            command=canvas.yview
        )

        canvas.configure(
            yscrollcommand=scroll.set
        )

        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        right = ttk.Frame(canvas)

        window_id = canvas.create_window(
            (0, 0), window=right, anchor="nw"
        )

        right.bind(
            "<Configure>",
            lambda e: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.bind(
            "<Configure>",
            lambda e: canvas.itemconfigure(
                window_id, width=e.width
            )
        )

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
            ("-1초", lambda: self.move(-round(self.fps))),
            ("이전 프레임", lambda: self.move(-1)),
            ("재생 / 정지", self.toggle_play),
            ("다음 프레임", lambda: self.move(1)),
            ("+1초", lambda: self.move(round(self.fps))),
            ("원본 크기", self.show_full)
        ]:
            ttk.Button(
                controls, text=label, command=action
            ).pack(side="left", padx=2)

        marks = ttk.Frame(left)
        marks.pack(pady=6)

        for label, key in [
            ("S: 가장 이른 접촉", "start"),
            ("M: 가장 유력한 접촉", "middle"),
            ("E: 가장 늦은 접촉", "end")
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
                "S와 E는 최초 접촉 가능 범위입니다. "
                "사고 전체의 시작과 끝이 아닙니다."
            )
        ).pack(pady=4)

        guide = ttk.LabelFrame(
            left, text="충돌 시각 검수 기준"
        )
        guide.pack(fill="x", padx=4, pady=4)

        guidance = (
            "S: 최초 접촉이 발생했을 수 있는 가장 이른 프레임\n"
            "M: 처음 접촉했다고 판단되는 대표 프레임\n"
            "E: 최초 접촉이 발생했을 수 있는 가장 늦은 프레임\n"
            "접촉이 명확하면 S, M, E를 같은 프레임으로 지정 가능.\n"
            "M을 특정하기 어렵다면 비워도 됩니다.\n"
            "E는 넘어지거나 날아가는 과정의 끝이 아닙니다.\n"
            "판단 불가 / 충돌 관찰 안 됨: S, M, E 생략 가능."
        )

        ttk.Label(
            guide,
            text=guidance,
            justify="left",
            wraplength=650
        ).pack(anchor="w", padx=8, pady=5)

        ttk.Button(
            guide,
            text="전체 검수 기준 및 입력 예시 보기",
            command=self.show_guide
        ).pack(fill="x", padx=8, pady=5)

        navigation = ttk.Frame(left)
        navigation.pack(pady=7)

        for label, action in [
            ("이전 영상", lambda: self.next_video(-1)),
            ("초기화", self.reset),
            ("다음 영상", lambda: self.next_video(1))
        ]:
            ttk.Button(
                navigation, text=label, command=action
            ).pack(side="left", padx=4)

        verdict_box = ttk.LabelFrame(
            right, text="1. 충돌 판단"
        )
        verdict_box.pack(fill="x", pady=3)

        for label, value in [
            ("1. 직접 충돌", "direct"),
            ("2. 간접 충돌 근거", "indirect"),
            ("3. 판단 불가", "undetermined"),
            ("4. 충돌 관찰 안 됨", "not_observed")
        ]:
            ttk.Radiobutton(
                verdict_box,
                text=label,
                variable=self.verdict,
                value=value
            ).pack(anchor="w", padx=8)

        occ_box = ttk.LabelFrame(
            right, text="접촉 장면이 가려졌나요?"
        )
        occ_box.pack(fill="x", pady=3)

        for label, value in [
            ("예", "yes"),
            ("아니요", "no"),
            ("모르겠음", "unknown")
        ]:
            ttk.Radiobutton(
                occ_box,
                text=label,
                variable=self.occlusion,
                value=value
            ).pack(side="left", padx=6)

        ttk.Label(
            right, text="충돌 판단 근거 - 무엇을 보고 판단했나요?"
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
            right, text="이 영상의 모델 예측 결과를 본 적 있나요?"
        )
        exposure_box.pack(fill="x", pady=3)

        for label, value in [
            ("아니요", "no"),
            ("예", "yes"),
            ("모르겠음", "unknown")
        ]:
            ttk.Radiobutton(
                exposure_box,
                text=label,
                variable=self.exposure,
                value=value
            ).pack(side="left", padx=5)

        ttk.Label(
            right,
            text="확인할 수 없는 항목은 비워도 됩니다."
        ).pack(anchor="w")

        ttk.Button(
            right,
            text="저장하고 다음 영상",
            command=self.save
        ).pack(fill="x", pady=8)


    def close(self):
        self.stop_play()
        if messagebox.askyesno(
            "프로그램 종료",
            "저장하지 않은 입력은 사라집니다. 종료할까요?"
        ):
            super().close()

    def show_guide(self):
        self.stop_play()

        window = tk.Toplevel(self.root)
        window.title("검수 기준 및 입력 예시")
        window.geometry("720x750")

        area = tk.Text(
            window,
            wrap="word",
            font=("Segoe UI", 12),
            padx=18,
            pady=15
        )

        bar = ttk.Scrollbar(
            window,
            command=area.yview
        )

        area.configure(yscrollcommand=bar.set)

        bar.pack(side="right", fill="y")
        area.pack(fill="both", expand=True)

        area.insert("1.0", """
[1. 충돌 시각 판단]

최초로 차량과 보행자가 물리적으로 접촉한 순간을 찾습니다.

S: 접촉이 발생했을 가능성이 있는 가장 이른 프레임
M: 최초 접촉으로 가장 유력한 프레임
E: 최초 접촉이 발생했을 가능성이 있는 가장 늦은 프레임

접촉이 명확하면 S, M, E를 같게 지정해도 됩니다.
M을 특정하기 어렵다면 비워도 됩니다.
E는 사고가 끝나거나 보행자가 넘어지는 시점이 아닙니다.
단순한 화면상 겹침만으로 접촉을 확정하지 않습니다.

[2. 충돌 판단 유형]

직접 충돌:
차량과 보행자의 실제 접촉이 관찰됨.

간접 충돌 근거:
직접적인 접촉은 보이지 않지만 접근, 자세 변화 등의
여러 정황으로 접촉 가능성을 판단할 수 있음.

판단 불가:
접촉 여부 또는 시각을 판단할 근거가 부족함.

충돌 관찰 안 됨:
영상 내에서 충돌이 관찰되지 않음.
실제로 사고가 없었다는 의미는 아님.

판단 불가와 충돌 관찰 안 됨은 S/M/E 지정 불필요.

[3. 충돌 판단 근거]

예시:
보행자가 차량 앞부분에 접근한 뒤 가려져
실제 접촉 장면을 확인하기 어려움.

[4. 위험 요소]

실제 영상에서 확인할 수 있는 위험 요소만 작성.

예시:
주차 차량으로 보행자의 접근 방향이 가려짐.
차량 진행 경로로 보행자가 진입함.

정확한 속도, 과속 여부, 법규 위반,
운전자의 의도는 확인되지 않으면 작성하지 않음.

[5. 사고 발생 전]

접촉 이전 차량과 보행자의 움직임을 작성.

예시:
차량이 전방으로 이동하고 보행자가
도로 우측에서 접근함.

[6. 사고 발생 과정]

접근, 접촉, 가려짐 등 실제 상황 작성.

예시:
차량과 보행자 사이의 거리가 줄어든 뒤
보행자가 화면 아래로 사라짐.

[7. 사고 발생 후]

사고 이후 실제로 관찰되는 움직임을 작성.

예시:
촬영 차량이 정차함.

[8. 판단이 어려운 정보]

예시:
실제 접촉 부위, 정확한 차량 속도,
보행자 부상 여부는 확인할 수 없음.

[9. 모델 예측 결과 노출 여부]

이 영상의 모델 또는 알고리즘 예측 결과를
본 적이 없으면 아니요를 선택합니다.
이미 본 적이 있다면 예를 선택합니다.

[10. 저장 방법]

모든 문장은 한국어로 간단하게 작성해도 됩니다.
확인할 수 없는 항목은 비워도 됩니다.
빈 항목은 null로 저장됩니다.

저장하고 다음 영상을 누르면 자동으로 이동합니다.
종료 후 다시 실행하면 미검수 영상부터 시작합니다.
저장하지 않은 입력은 영상 이동이나 종료 시 사라집니다.

[단축키]

Space: 재생 / 정지
왼쪽 / 오른쪽 방향키: 한 프레임 이동
A / D: 약 1초 이동
S / M / E: 충돌 시각 지정
1 / 2 / 3 / 4: 충돌 판단 선택
Enter: 저장하고 다음 영상
N: 다음 영상
R: 초기화

위의 입력 예시는 실제 검수 영상의 정답이 아닙니다.
영상에서 직접 관찰한 내용만 입력해주세요.
""")

        area.configure(state="disabled")

    def update_marks(self):
        names = {
            "start": "S (최초 가능)",
            "middle": "M (대표 추정)",
            "end": "E (최후 가능)"
        }

        parts = []

        for key, value in self.marks.items():
            text = (
                "미지정" if value is None
                else f"{value / self.fps:.3f}초"
            )
            parts.append(f"{names[key]}: {text}")

        self.mark_text.set(" | ".join(parts))

    def reset(self):
        self.stop_play()
        if messagebox.askyesno(
            "초기화",
            "현재 입력한 내용을 모두 지울까요?"
        ):
            self.reset_fields()

    def next_video(self, delta):
        self.stop_play()
        index = self.video_index + delta

        if not 0 <= index < len(base.VIDEOS):
            messagebox.showinfo(
                "안내", "이 방향에 더 이상 영상이 없습니다."
            )
            return

        if messagebox.askyesno(
            "영상 이동",
            "저장하지 않은 입력이 사라집니다. 이동할까요?"
        ):
            self.video_index = index
            self.load_video()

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
            f"검수 완료: {done}/{len(base.VIDEOS)}"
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
                "충돌 판단 누락",
                "충돌 판단 항목을 선택해주세요."
            )
            return

        if not evidence:
            messagebox.showwarning(
                "판단 근거 누락",
                "충돌 판단 근거 또는 판단하기 어려운 이유를 적어주세요."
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
                    "잘못된 접촉 범위",
                    "S와 E를 올바르게 지정해주세요."
                )
                return

            if m is not None and not s <= m <= e:
                messagebox.showwarning(
                    "잘못된 대표 시점",
                    "M은 S와 E 사이에 있어야 합니다."
                )
                return

        else:
            s = m = e = None

        exposure = self.exposure.get()

        if exposure == "unknown":
            messagebox.showwarning(
                "모델 결과 확인 여부",
                "예측 결과를 본 적 있는지 선택해주세요."
            )
            return

        qa = {
            key: widget.get("1.0", "end").strip() or None
            for key, widget in self.qa_fields.items()
        }

        if any(value is None for value in qa.values()):
            if not messagebox.askyesno(
                "비어 있는 항목",
                "비어 있는 항목은 판단 불가(null)로 저장할까요?"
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
            "저장 완료",
            "모든 영상의 검수 기록이 저장되었습니다."
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = VisualQAReviewer(root)
    root.mainloop()
