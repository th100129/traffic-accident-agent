"""Read-only duplicate audit for AI Hub source ZIPs.
Exact byte duplicates: ZIP size/CRC32 prefilter, then SHA-256.
Identifier overlap is reported separately and is not proof of duplication.
"""
import argparse
import csv
import hashlib
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

from tqdm import tqdm

EXT = {"video": {".mp4"}, "image": {".png", ".jpg", ".jpeg"}}
BASE = ["split", "category", "data_type", "zip_name", "file_name", "entry_index", "size_bytes", "crc32"]


def save(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row.get(k, "") for k in fields} for row in rows)


def hash_member(zf, info):
    digest = hashlib.sha256()
    with zf.open(info) as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Exact duplicate and split-overlap audit")
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    output = root.parent / "data_quality_reports" / "duplicates"
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in root.rglob("*.zip")
                   if p.name.startswith(("TS_", "VS_"))
                   and ("_영상_" in p.name or "_이미지_" in p.name))
    if not paths:
        raise RuntimeError("No source ZIP archives found")
    buckets = defaultdict(list)
    video_ids = defaultdict(list)
    image_parent_ids = defaultdict(list)
    errors = []
    stats = Counter()
    with ExitStack() as stack:
        for path in tqdm(paths, desc="ZIP index", unit="zip"):
            split = "train" if path.name.startswith("TS_") else "validation"
            kind = "video" if "_영상_" in path.name else "image"
            category = path.stem.split("_")[-1]
            meta = dict(split=split, category=category, data_type=kind, zip_name=path.name)
            try:
                zf = stack.enter_context(zipfile.ZipFile(path))
                infos = zf.infolist()
            except Exception as e:
                errors.append(dict(meta, error=f"{type(e).__name__}: {e}"))
                continue
            count = 0
            for i, info in enumerate(infos):
                name = PurePosixPath(info.filename.replace("\\", "/"))
                if info.is_dir() or name.suffix.lower() not in EXT[kind]:
                    continue
                row = dict(meta, file_name=info.filename, entry_index=i,
                           size_bytes=info.file_size, crc32=f"{info.CRC:08x}")
                buckets[(kind, info.file_size, info.CRC)].append((row, zf, info))
                if kind == "video":
                    video_ids[name.stem.casefold()].append(row)
                elif name.parent.name:
                    # Folder-name overlap is only a heuristic, not a verified video ID.
                    image_parent_ids[name.parent.name.casefold()].append(row)
                stats[(kind, split)] += 1
                count += 1
            if count == 0:
                errors.append(dict(meta, error="No expected source files"))
        candidates = [members for members in buckets.values() if len(members) > 1]
        print(f"CRC/size candidate groups: {len(candidates):,}")
        print(f"Candidate files: {sum(map(len, candidates)):,}")
        duplicates = []
        dup_groups = []
        hashed = 0
        for members in tqdm(candidates, desc="SHA-256 verification", unit="group"):
            exact = defaultdict(list)
            for row, zf, info in members:
                try:
                    sha = hash_member(zf, info)
                    hashed += 1
                    exact[sha].append(row)
                except Exception as e:
                    errors.append(dict(row, error=f"{type(e).__name__}: {e}"))
            for sha, rows in exact.items():
                if len(rows) < 2:
                    continue
                group_id = f"D{len(dup_groups)+1:06d}"
                counts = Counter(row["split"] for row in rows)
                cross = bool(counts["train"] and counts["validation"])
                dup_groups.append(dict(group_id=group_id, data_type=rows[0]["data_type"],
                                       sha256=sha, file_count=len(rows), train_count=counts["train"],
                                       validation_count=counts["validation"], cross_split=int(cross),
                                       redundant_count=len(rows)-1))
                duplicates.extend(dict(row, group_id=group_id, sha256=sha, cross_split=int(cross))
                                  for row in rows)
    overlaps = []
    for kind, ids in (("video_stem", video_ids), ("image_parent_folder", image_parent_ids)):
        for identifier, rows in sorted(ids.items()):
            counts = Counter(row["split"] for row in rows)
            if counts["train"] and counts["validation"]:
                overlaps.append(dict(id_kind=kind, identifier=identifier,
                                     train_count=counts["train"], validation_count=counts["validation"],
                                     train_example=next(r["file_name"] for r in rows if r["split"] == "train"),
                                     validation_example=next(r["file_name"] for r in rows if r["split"] == "validation")))
    save(output / "duplicate_groups.csv", ["group_id", "data_type", "sha256", "file_count", "train_count", "validation_count", "cross_split", "redundant_count"], dup_groups)
    save(output / "duplicate_members.csv", ["group_id", "sha256", "cross_split"] + BASE, duplicates)
    save(output / "split_id_overlap.csv", ["id_kind", "identifier", "train_count", "validation_count", "train_example", "validation_example"], overlaps)
    save(output / "duplicate_check_errors.csv", BASE + ["error"], errors)
    summary = []
    for kind in ("video", "image"):
        groups = [g for g in dup_groups if g["data_type"] == kind]
        row = dict(data_type=kind, train_files=stats[(kind, "train")],
                   validation_files=stats[(kind, "validation")], duplicate_groups=len(groups),
                   duplicate_files=sum(g["file_count"] for g in groups),
                   redundant_files=sum(g["redundant_count"] for g in groups),
                   cross_split_groups=sum(g["cross_split"] for g in groups))
        summary.append(row)
        print(f"\n=== {kind} ===")
        for key, value in row.items():
            if key != "data_type":
                print(f"{key:25} | {value:,}")
    save(output / "duplicate_summary.csv", list(summary[0]), summary)
    print(f"\nIndexed files: {sum(stats.values()):,}")
    print(f"SHA-256 verified files: {hashed:,}")
    for kind in ("video_stem", "image_parent_folder"):
        print(f"Cross-split {kind}: {sum(r['id_kind'] == kind for r in overlaps):,}")
    print(f"Check errors: {len(errors):,}")
    print(f"Reports: {output}")
    print("Audit only: source data unchanged. Near-duplicates not checked.")
    if errors:
        print("WARNING: audit incomplete; review duplicate_check_errors.csv")


if __name__ == "__main__":
    main()
