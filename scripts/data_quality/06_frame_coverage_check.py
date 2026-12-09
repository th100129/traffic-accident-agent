"""Read-only frame coverage and temporal-label audit using existing reports.
No image/video decoding. Frame-number gaps are descriptive, not proof of lost frames.
"""
import argparse
import csv
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def norm_id(value):
    return str(value or '').replace('\\', '/').rsplit('/', 1)[-1].removesuffix('.mp4').casefold()


def parse_frame(value):
    try:
        n = int(value)
        return n if n >= 0 else None
    except (TypeError, ValueError):
        return None


def temporal_keys(data):
    """Collect potential event timing keys, not validated collision timestamps."""
    found = {}
    def visit(obj, path=''):
        if isinstance(obj, dict):
            for k, v in obj.items():
                p = f'{path}.{k}' if path else k
                key = re.sub(r'[^a-z0-9가-힣]', '', k.casefold())
                event = any(s in key for s in ('accident', 'collision', 'impact', 'crash', '사고', '충돌', '충격'))
                timing = any(s in key for s in ('time', 'frame', 'timestamp', 'second', '시각', '시간', '프레임', '시점'))
                if event and timing and not isinstance(v, (dict, list)):
                    found[p] = v
                if isinstance(v, (dict, list)):
                    visit(v, p)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                if isinstance(v, (dict, list)):
                    visit(v, f'{path}[{i}]')
    visit(data)
    return found


def coverage(rows):
    frames = Counter(n for r in rows if (n := parse_frame(r['frame_number'])) is not None)
    clean = {n for r in rows if r['status'] == 'PASS' and (n := parse_frame(r['frame_number'])) is not None}
    keys = sorted(frames)
    gaps = sum(b-a-1 for a,b in zip(keys,keys[1:]))
    return dict(image_rows=len(rows), valid_number_rows=sum(frames.values()),
                invalid_number_rows=len(rows)-sum(frames.values()), unique_frame_numbers=len(keys),
                duplicate_number_rows=sum(frames.values())-len(keys),
                first_frame=keys[0] if keys else '', last_frame=keys[-1] if keys else '',
                internal_gap_count=gaps, bbox_pass_rows=sum(r['status']=='PASS' for r in rows),
                bbox_pass_unique_frames=len(clean),
                original_train_images=sum(r['split']=='train' for r in rows),
                original_validation_images=sum(r['split']=='validation' for r in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    a=p.parse_args(); root=a.data_root.resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    reports=root.parent/'data_quality_reports'
    images=read_csv(reports/'bbox'/'bbox_image_results.csv')
    videos=read_csv(reports/'normalized_labels'/'normalized_video_labels.csv')
    if not images or not videos: raise RuntimeError('Empty input audit report')
    vi={}
    for r in videos:
        k=norm_id(r['video_id'])
        if not k or k in vi: raise ValueError(f'Missing or duplicate MP4 video ID: {k}')
        vi[k]=r
    image_groups=defaultdict(list); errors=[]
    for r in images:
        k=norm_id(r['video_id'])
        if not k:
            errors.append(dict(stage='image_id',label_zip=r['label_zip'],label_file=r['label_file'],error='Missing video_id'))
        else: image_groups[k].append(r)
    archives={}
    wanted={r['label_zip'] for r in videos}
    for z in root.rglob('*.zip'):
        if z.name not in wanted: continue
        if z.name in archives: raise ValueError(f'Duplicate ZIP name: {z.name}')
        archives[z.name]=z
    timing={}; grouped=defaultdict(list)
    for k,r in vi.items(): grouped[r['label_zip']].append((k,r))
    for name, items in sorted(grouped.items()):
        try:
            with zipfile.ZipFile(archives[name]) as z:
                for k,r in items:
                    try:
                        with z.open(r['label_file']) as f: d=json.load(f)
                        timing[k]=temporal_keys(d)
                    except Exception as e:
                        errors.append(dict(stage='video_label',label_zip=name,label_file=r['label_file'],error=str(e)))
        except Exception as e:
            errors.append(dict(stage='archive',label_zip=name,label_file='',error=str(e)))
    result=[]; metrics=Counter(video_ids=len(vi),image_rows=len(images),image_video_ids=len(image_groups),errors=len(errors))
    for k in sorted(set(vi)|set(image_groups)):
        v=vi.get(k); rows=image_groups.get(k,[]); cov=coverage(rows)
        relation='MATCHED' if v is not None and rows else 'VIDEO_ONLY' if v is not None else 'IMAGE_ONLY'
        integrity='NOT_APPLICABLE' if v is None else 'EXCLUDED' if v['integrity_excluded']=='1' else 'PASS'
        status='NOT_APPLICABLE' if v is None else 'READ_ERROR' if k not in timing else 'CANDIDATE_KEYS_FOUND' if timing[k] else 'NO_CANDIDATE_KEYS_FOUND'
        result.append(dict(video_id=(v['video_id'] if v else rows[0]['video_id']),relation=relation,
                           original_video_split=v['split'] if v else '',category=v['category'] if v else '',
                           integrity=integrity,**cov,timing_key_status=status,
                           timing_candidate_values=json.dumps(timing.get(k,{}),ensure_ascii=False)))
        metrics['relation_'+relation]+=1; metrics['timing_'+status]+=1
        if cov['internal_gap_count']: metrics['ids_with_internal_frame_gaps']+=1
        if cov['duplicate_number_rows']: metrics['ids_with_duplicate_frame_numbers']+=1
        if cov['invalid_number_rows']: metrics['ids_with_invalid_frame_numbers']+=1
        if relation=='MATCHED' and integrity=='PASS':
            metrics['healthy_mp4_with_image_labels']+=1
            if cov['bbox_pass_unique_frames']: metrics['healthy_mp4_with_bbox_pass_frames']+=1
    out=reports/'frame_coverage'; out.mkdir(parents=True,exist_ok=True)
    save_csv(out/'frame_coverage_by_video.csv',result,list(result[0]))
    save_csv(out/'frame_coverage_summary.csv',[dict(metric=k,count=v) for k,v in sorted(metrics.items())],['metric','count'])
    save_csv(out/'frame_coverage_errors.csv',errors,['stage','label_zip','label_file','error'])
    print('\n=== Frame coverage and temporal label audit ===')
    for k,v in sorted(metrics.items()): print(f'{k:42} | {v:,}')
    print(f'Reports: {out}')
    print('No collision time inferred; no original data modified.')
    if errors: print('WARNING: audit incomplete; see errors CSV.')

if __name__=='__main__': main()
