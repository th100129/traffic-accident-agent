"""Read-only video pHash candidate audit; does not modify source or split.
Requires OpenCV, NumPy and tqdm. Sampled visual similarity is not proof of identity.
"""
import argparse
import csv
import itertools
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from statistics import median

import cv2
import numpy as np
from tqdm import tqdm


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def member_key(row):
    return tuple(row[k] for k in ('split', 'zip_name', 'file_name'))


def phash(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(gray.astype(np.float32))[:8, :8].flatten()[1:]
    # DC coefficient omitted: 63-bit perceptual hash.
    bits = low > np.median(low)
    return sum(int(bit) << i for i, bit in enumerate(bits))


def fingerprint(path, n):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Video open failed')
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < n:
            raise ValueError(f'Not enough frames: {total}')
        targets = np.rint(np.linspace(0.05*(total-1), 0.95*(total-1), n)).astype(int)
        wanted = set(targets.tolist())
        hashes = []
        index = 0
        while index <= targets[-1]:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f'Decode stopped at frame {index}')
            if index in wanted:
                hashes.append(phash(frame))
            index += 1
        if len(hashes) != n:
            raise ValueError(f'Expected {n} hashes; got {len(hashes)}')
        return hashes
    finally:
        cap.release()


def compare(a, b, frame_threshold, median_threshold, min_fraction):
    # Aligned normalized sample positions and +/- one sampled position.
    # At least seven positions are compared for the default nine samples.
    choices = []
    for offset in (0, -1, 1):
        distances = [(x ^ b[i+offset]).bit_count() for i, x in enumerate(a)
                     if 0 <= i+offset < len(b)]
        if len(distances) < max(3, len(a)-2):
            continue
        med = median(distances)
        hits = sum(d <= frame_threshold for d in distances)
        fraction = hits / len(distances)
        if med <= median_threshold and fraction >= min_fraction:
            choices.append(dict(offset=offset, compared_frames=len(distances),
                                median_distance=med, matching_frames=hits,
                                matching_fraction=round(fraction, 6),
                                max_distance=max(distances)))
    return min(choices, key=lambda x: (x['median_distance'], -x['matching_fraction'], abs(x['offset']))) if choices else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--samples', type=int, default=9)
    p.add_argument('--frame-threshold', type=int, default=10)
    p.add_argument('--median-threshold', type=int, default=8)
    p.add_argument('--min-fraction', type=float, default=0.8)
    args = p.parse_args()
    if args.samples < 5 or not (0 <= args.frame_threshold <= 63 and 0 <= args.median_threshold <= 63 and 0 < args.min_fraction <= 1):
        p.error('Invalid sampling or comparison thresholds')
    root = args.data_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    reports = root.parent / 'data_quality_reports'
    out = reports / 'near_duplicates'
    out.mkdir(parents=True, exist_ok=True)
    excluded = {member_key(r) for r in read_csv(reports / 'excluded_videos.csv')}
    if read_csv(reports / 'duplicates' / 'duplicate_check_errors.csv'):
        raise RuntimeError('Exact duplicate audit has errors')
    exact = {member_key(r): r['group_id'] for r in read_csv(reports / 'duplicates' / 'duplicate_members.csv') if r['data_type']=='video'}
    paths = sorted(p for p in root.rglob('*.zip') if p.name.startswith(('TS_', 'VS_')) and '_영상_' in p.name)
    if not paths or len({p.name for p in paths}) != len(paths):
        raise RuntimeError('Missing or ambiguous video ZIPs')
    rows, errors, skipped = [], [], []
    fields = ['split','category','zip_name','file_name','video_id','exact_group']
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp) / 'sample.mp4'
        for path in paths:
            meta = dict(split='train' if path.name.startswith('TS_') else 'validation', category=path.stem.split('_')[-1], zip_name=path.name)
            try:
                with zipfile.ZipFile(path) as z:
                    infos = [i for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith('.mp4')]
                    if not infos:
                        raise ValueError('No MP4 files')
                    for info in tqdm(infos, desc=path.name, unit='video'):
                        row = dict(meta, file_name=info.filename, video_id=PurePosixPath(info.filename.replace('\\','/')).stem)
                        k = member_key(row)
                        row['exact_group'] = exact.get(k, '')
                        if k in excluded:
                            skipped.append(row)
                            continue
                        try:
                            with z.open(info) as src, temp.open('wb') as dst:
                                shutil.copyfileobj(src, dst)
                            hashes = fingerprint(temp, args.samples)
                            rows.append(dict(row, hashes=hashes))
                        except Exception as e:
                            errors.append(dict(row, error=f'{type(e).__name__}: {e}'))
                        finally:
                            temp.unlink(missing_ok=True)
            except Exception as e:
                errors.append(dict(meta, error=f'{type(e).__name__}: {e}'))
    if {member_key(r) for r in skipped} != excluded:
        errors.append(dict(error='Some integrity exclusions did not match a source video'))
    pairs = []
    stats = Counter(fingerprinted=len(rows), integrity_skipped=len(skipped), errors=len(errors))
    for a, b in tqdm(itertools.combinations(rows, 2), total=len(rows)*(len(rows)-1)//2, desc='Compare video pairs', unit='pair'):
        if a['exact_group'] and a['exact_group'] == b['exact_group']:
            stats['known_exact_pairs_skipped'] += 1
            continue
        stats['compared_pairs'] += 1
        result = compare(a['hashes'], b['hashes'], args.frame_threshold, args.median_threshold, args.min_fraction)
        if result is None:
            continue
        cross = a['split'] != b['split']
        stats['near_duplicate_candidate_pairs'] += 1
        stats['cross_split_candidate_pairs' if cross else 'within_split_candidate_pairs'] += 1
        pairs.append(dict(**{'a_'+k:a[k] for k in fields}, **{'b_'+k:b[k] for k in fields},
                          cross_split=int(cross), category_conflict=int(a['category']!=b['category']), **result))
    pair_fields = [prefix+k for prefix in ('a_','b_') for k in fields] + ['cross_split','category_conflict','offset','compared_frames','median_distance','matching_frames','matching_fraction','max_distance']
    pairs.sort(key=lambda x:(-x['cross_split'],x['median_distance'],-x['matching_fraction']))
    save_csv(out/'near_duplicate_pairs.csv', pair_fields, pairs)
    save_csv(out/'video_fingerprints.csv', fields+['phashes'], [dict(r,phashes=' '.join(f'{h:016x}' for h in r['hashes'])) for r in rows])
    save_csv(out/'near_duplicate_errors.csv', fields+['error'], errors)
    save_csv(out/'integrity_skipped.csv', fields, skipped)
    for k in ('near_duplicate_candidate_pairs','cross_split_candidate_pairs','within_split_candidate_pairs','known_exact_pairs_skipped','compared_pairs'):
        stats.setdefault(k,0)
    stats.update(dict(samples=args.samples, frame_threshold=args.frame_threshold, median_threshold=args.median_threshold))
    save_csv(out/'near_duplicate_summary.csv',['metric','count'],[dict(metric=k,count=v) for k,v in sorted(stats.items())]+[dict(metric='min_fraction',count=args.min_fraction)])
    print('\n=== Video near-duplicate candidate audit ===')
    for k,v in sorted(stats.items()):
        print(f'{k:35} | {v:,}')
    print(f'Reports: {out}')
    print('Candidates only. Manual review required. No source or split changes.')
    if errors:
        print('WARNING: audit incomplete; see near_duplicate_errors.csv')


if __name__ == '__main__':
    main()
