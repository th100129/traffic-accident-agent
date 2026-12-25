"""Resolve QA samples to source ZIP members."""

import csv
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class MediaRef:
    input_type: str
    zip_path: Path
    member: str


class MediaResolver:
    def __init__(self, raw_root, manifest_path, split):
        self.raw_root = Path(raw_root).resolve()
        self.split = split
        self.records = {}
        self.zip_members = {}

        if not self.raw_root.is_dir():
            raise FileNotFoundError(self.raw_root)

        with Path(manifest_path).open(
            encoding="utf-8-sig"
        ) as f:
            for row in csv.DictReader(f):
                if (
                    row.get("final_split") or row["split"]
                ) != split:
                    raise ValueError("Manifest split mismatch")

                video_id = row["video_id"]

                if video_id in self.records:
                    raise ValueError(
                        f"Duplicate video ID: {video_id}"
                    )

                self.records[video_id] = row

    def _archive(self, relative_path):
        path = (self.raw_root / relative_path).resolve()

        if not path.is_relative_to(self.raw_root):
            raise ValueError(
                f"Path outside raw root: {relative_path}"
            )

        if not path.is_file():
            raise FileNotFoundError(path)

        return path

    def _member(
        self, archive, expected, allow_basename=False
    ):
        if archive not in self.zip_members:
            with zipfile.ZipFile(archive) as z:
                self.zip_members[archive] = tuple(
                    z.namelist()
                )

        names = self.zip_members[archive]

        matches = [
            name for name in names
            if name == expected
        ]

        if not matches and allow_basename:
            basename = PurePosixPath(expected).name

            matches = [
                name for name in names
                if PurePosixPath(name).name == basename
            ]

        if len(matches) != 1:
            raise ValueError(
                f"Expected one ZIP member for {expected}; "
                f"found {len(matches)} in {archive}"
            )

        return matches[0]

    def resolve(self, sample):
        if sample.split != self.split:
            raise ValueError(
                f"Split mismatch: {sample.qa_id}"
            )

        row = self.records[sample.video_id]

        if row["group_id"] != sample.group_id:
            raise ValueError(
                f"Group mismatch: {sample.qa_id}"
            )

        if sample.input_type == "video":
            archive = self._archive(
                row["source_zip_path"]
            )

            member = self._member(
                archive,
                row["source_file"],
                allow_basename=True,
            )

        elif sample.input_type == "image":
            evidence = sample.evidence

            archive = self._archive(
                evidence["image_zip_path"]
            )

            member = self._member(
                archive,
                evidence["image_file"],
            )

        else:
            raise ValueError(
                f"Unknown input type: {sample.input_type}"
            )

        return MediaRef(
            sample.input_type,
            archive,
            member,
        )