"""Merge validated fault and BBox V2 QA without modifying inputs (Python 3.10+)."""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
SIZES = {'train': 659, 'validation': 82, 'test': 82}
FAULT = ('fault_ratio', 'fault_reasoning')
BBOX = {'accident_participant': 1, 'object_detection': 1, 'object_count': 2, 'spatial_relation': 1}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def index(records, name):
    result = {}
    for row in records:
        vid = row['video_id']
        require(isinstance(vid, str) and bool(vid), f'{name}: invalid video_id')
        require(vid not in result, f'{name}: duplicate {vid}')
        result[vid] = row
    return result


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def valid_answer(q):
    a = q['answer']
    require(a is None or (isinstance(a, str) and bool(a.strip())), f'invalid answer: {q}')
    require(isinstance(q['question'], str) and bool(q['question'].strip()), f'invalid question: {q}')
    return a is not None


def read_fault(draft, split, category, manifest):
    result = {}
    for suffix in ('qa', 'excluded'):
        path = draft / f'{split}_{category}_{suffix}.jsonl'
        for r in jsonl(path):
            vid = r['video_id']
            require(vid in manifest and vid not in result and r['split'] == split, f'{path}: unexpected/duplicate video {vid}')
            require(len(r['qa_pairs']) == 1, f'{vid}: expected one {category}')
            q = dict(r['qa_pairs'][0])
            require(q['category'] == category and q['qa_id'] == f'{vid}_{category}', f'{vid}: wrong old QA id/category')
            is_valid = valid_answer(q)
            require(is_valid == (suffix == 'qa'), f'{vid}: inconsistent fault exclusion')
            q.update(qa_id=f'{vid}_{category}_01', source=['label', 'pdf'], is_valid=is_valid, input_type='video', evidence=None)
            if not is_valid:
                reason = r.get('exclusion_reason')
                require(isinstance(reason, str) and bool(reason), f'{vid}: missing exclusion reason')
                q['exclusion_reason'] = reason
            result[vid] = q
    require(set(result) == set(manifest), f'{split}: incomplete {category} coverage')
    return result


def check_bbox(q, vid):
    cat = q['category']
    require(cat in BBOX, f'{vid}: unknown BBox category {cat}')
    require(q['qa_id'] in {f'{vid}_{cat}_{i:02d}' for i in range(1, BBOX[cat]+1)}, f'{vid}: wrong BBox ID')
    v = valid_answer(q)
    require(type(q['is_valid']) is bool and q['is_valid'] == v, f'{vid}: invalid flag')
    require(q['source'] == ['bbox'], f'{vid}: incorrect BBox source')
    require(q['input_type'] == ('video' if cat == 'accident_participant' else 'frame'), f'{vid}: incorrect input type')
    ev = q['evidence']
    require((ev is not None) == v, f'{vid}: evidence validity mismatch')
    if v:
        require(isinstance(ev, dict) and type(ev.get('frame_number')) is int and ev['frame_number'] >= 0, f'{vid}: invalid frame number')
        for field in ('image_zip_path', 'image_file', 'label_zip_path', 'label_file'):
            require(isinstance(ev.get(field), str) and bool(ev[field]), f'{vid}: missing evidence {field}')
    else:
        require(isinstance(q.get('exclusion_reason'), str) and bool(q['exclusion_reason']), f'{vid}: missing BBox exclusion reason')


def merge(data, draft, output, prefix='videos', sizes=None):
    sizes = SIZES if sizes is None else sizes
    output = output.resolve()
    require(not output.exists(), f'Output already exists: {output}. Choose a new --output-dir.')
    labels = index(jsonl(data/'refined_labels.jsonl'), 'refined labels')
    require(len(labels) == sum(sizes.values()), 'Unexpected refined label total')
    seen_vid, seen_qa, group_splits = set(), set(), {}
    results, summary = {}, {}
    for split, size in sizes.items():
        manifest = index(csv_rows(data/f'{split}_manifest.csv'), split)
        require(len(manifest) == size, f'{split}: wrong manifest size')
        require(set(manifest) == {v for v, r in labels.items() if r['split'] == split}, f'{split}: labels/manifest ID mismatch')
        bbox = index(jsonl(draft/'bbox_v2'/f'{split}_bbox_qa.jsonl'), f'{split} BBox')
        require(set(bbox) == set(manifest), f'{split}: BBox coverage mismatch')
        fault = {c: read_fault(draft, split, c, manifest) for c in FAULT}
        records, stats = [], defaultdict(Counter)
        for vid, row in sorted(manifest.items()):
            group = row['group_id']
            require(bool(group) and row['retained'] == '1' and row['final_split'] == split, f'{vid}: invalid manifest')
            require(labels[vid]['group_id'] == group, f'{vid}: label group mismatch')
            require(vid not in seen_vid and group_splits.get(group, split) == split, f'{vid}: split leakage')
            seen_vid.add(vid)
            group_splits[group] = split
            require(row['source_file'] == vid + '.mp4', f'{vid}: video filename mismatch')
            path = str(PurePosixPath(prefix)/row['source_file'])
            b = bbox[vid]
            require((b['group_id'], b['split'], b['video_path']) == (group, split, path), f'{vid}: BBox metadata mismatch')
            require(Counter(q['category'] for q in b['qa_pairs']) == BBOX, f'{vid}: wrong BBox category counts')
            for q in b['qa_pairs']:
                check_bbox(q, vid)
            pairs = [fault[c][vid] for c in FAULT] + b['qa_pairs']
            require(len(pairs) == 7, f'{vid}: wrong QA total')
            for q in pairs:
                key = q['qa_id']
                require(key not in seen_qa, f'duplicate QA: {key}')
                seen_qa.add(key)
                stats[q['category']]['valid' if q['is_valid'] else 'invalid'] += 1
            records.append(dict(video_id=vid, group_id=group, video_path=path, split=split, qa_pairs=pairs))
        valid = sum(x['valid'] for x in stats.values())
        summary[split] = dict(videos=len(records), qa_total=7*len(records), qa_valid=valid, qa_invalid=7*len(records)-valid, categories={k: {'valid': v['valid'], 'invalid': v['invalid']} for k,v in stats.items()})
        results[split] = records
    require(seen_vid == set(labels), 'Overall video coverage mismatch')
    summary['all'] = {k: sum(v[k] for v in summary.values()) for k in ('videos', 'qa_total', 'qa_valid', 'qa_invalid')}
    # Write only after every split passes structural validation.
    output.mkdir(parents=True, exist_ok=False)
    for split, records in results.items():
        target = output/f'{split}_qa.jsonl'
        with target.open('x', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False)+'\n')
        require(list(jsonl(target)) == records, f'{split}: round-trip check failed')
    with (output/'qa_summary.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Merge validation: PASS')
    print('Saved:', output)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path(os.environ['DATA_DIR']) if 'DATA_DIR' in os.environ else None)
    p.add_argument('--qa-dir', type=Path, default=ROOT/'data'/'qa_draft')
    p.add_argument('--output-dir', type=Path, default=ROOT/'data'/'fault_bbox_qa')
    p.add_argument('--video-prefix', default='videos')
    a = p.parse_args()
    if a.data_dir is None:
        p.error('Set DATA_DIR or supply --data-dir')
    merge(a.data_dir, a.qa_dir, a.output_dir, a.video_prefix)

if __name__ == '__main__':
    main()
