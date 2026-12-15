"""Build conservative BBox QA (Python 3.10+, standard library only)."""
import argparse
import csv
import hashlib
import json
import math
import os
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
CLASSES = {
    'vehicle': '차량', 'pedestrian': '보행자', 'crosswalk': '횡단보도',
    'traffic-sign': '교통표지판', 'traffic-light-green': '녹색 신호등',
    'traffic-light-red': '적색 신호등', 'traffic-light-etc': '기타 신호등',
    'two-wheeled-vehicle': '이륜차', 'bike': '자전거',
}
QUESTIONS = {
    'accident_participant': '이 사고에 직접 관여한 객체의 종류는 무엇인가요?',
    'object_detection': '제시된 프레임에서 어떤 종류의 객체가 관찰되나요?',
    'object_count': '제시된 프레임에서 보행자는 몇 명인가요?',
    'spatial_relation': '제시된 프레임에서 보행자는 차량의 화면상 왼쪽과 오른쪽 중 어느 쪽에 있나요?',
}
SIZES = {'train': 659, 'validation': 82, 'test': 82}


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def rank(row):
    # Reproducible selection, independent of manifest row order.
    return hashlib.sha256(('bbox-qa-v1|' + row['video_id'] + '|' + row['frame_number'] + '|' + row['label_file']).encode()).hexdigest()


def evidence(row):
    return {
        'frame_number': int(row['frame_number']),
        'image_zip_path': row['source_zip_path'],
        'image_file': row['source_file'],
        'label_zip_path': row['label_zip_path'],
        'label_file': row['label_file'],
    }


def validate_frame(data, row):
    if Path(data['video_file_name']).stem != row['video_id']:
        raise ValueError('video_id_mismatch')
    if int(data['sequence_frame_number']) != int(row['frame_number']):
        raise ValueError('frame_number_mismatch')
    if PurePosixPath(row['source_file']).name != data['file_name']:
        raise ValueError('image_filename_mismatch')
    w, h = int(data['width']), int(data['height'])
    if w <= 0 or h <= 0 or (w, h) != (int(row['width']), int(row['height'])) or (w, h) != (int(row['actual_width']), int(row['actual_height'])):
        raise ValueError('image_size_mismatch')
    objs = data['objects']
    if not isinstance(objs, list) or len(objs) != int(row['objects']):
        raise ValueError('object_count_mismatch')
    for obj in objs:
        if not isinstance(obj['category'], str) or not obj['category'].strip():
            raise ValueError('invalid_category')
        for flag in ('isObjectA', 'isObjectB', 'isObjectOthers'):
            if type(obj[flag]) is not bool:
                raise ValueError('invalid_role_flag')
        box = obj['bbox']
        if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
            raise ValueError('invalid_bbox')
        x, y, bw, bh = box
        if min(x, y) < 0 or min(bw, bh) <= 0 or x+bw > w or y+bh > h:
            raise ValueError('bbox_out_of_bounds')
    return objs, w


def new_state():
    return {'a': set(), 'b': set(), 'ambiguous': False, 'errors': 0,
            'frames': 0, 'general': None, 'count_pedestrian': None, 'count_vehicle': None, 'pair': None, 'spatial': None}


def choose(state, key, score, value):
    current = state[key]
    if current is None or score < current[0]:
        state[key] = (score, value)


def analyze_frame(state, row, objs, width):
    state['frames'] += 1
    counts = Counter(o['category'] for o in objs)
    a = [o for o in objs if o['isObjectA']]
    b = [o for o in objs if o['isObjectB']]
    state['a'].update(o['category'] for o in a)
    state['b'].update(o['category'] for o in b)
    ambiguous = len(a) > 1 or len(b) > 1 or any(o['isObjectA'] and o['isObjectB'] for o in objs)
    state['ambiguous'] |= ambiguous
    r = rank(row)
    ev = evidence(row)
    if counts and set(counts).issubset(CLASSES):
        priority = 0 if counts['pedestrian'] and counts['vehicle'] else 1
        names = [ko for cat, ko in CLASSES.items() if counts[cat]]
        choose(state, 'general', (priority, r), ('관찰되는 객체 종류는 ' + ', '.join(names) + '입니다.', ev))
    for cat, question, unit in [
        ('pedestrian', QUESTIONS['object_count'], '명'),
        ('vehicle', '제시된 프레임에서 차량은 몇 대인가요?', '대'),
    ]:
        if counts[cat] > 0:
            choose(state, 'count_' + cat, (r,),
                   (question, f'{counts[cat]}{unit}입니다.', ev))
    if ambiguous or len(a) != 1 or len(b) != 1 or a[0]['category'] != 'pedestrian' or b[0]['category'] != 'vehicle':
        return
    choose(state, 'pair', (r,), ev)
    # With multiple pedestrians/vehicles the question would be visually ambiguous.
    if counts['pedestrian'] != 1 or counts['vehicle'] != 1:
        return
    ax, _, aw, _ = a[0]['bbox']
    bx, _, bw, _ = b[0]['bbox']
    # Only non-overlapping horizontal boxes with a clear center gap.
    delta = (ax + aw/2) - (bx + bw/2)
    if abs(delta) < width * 0.05:
        return
    if ax + aw <= bx:
        answer = '차량의 화면상 왼쪽에 위치합니다.'
    elif bx + bw <= ax:
        answer = '차량의 화면상 오른쪽에 위치합니다.'
    else:
        return
    choose(state, 'spatial', (r,), (answer, ev))


def role_reason(state):
    if state['errors']:
        return 'frame_read_or_validation_error'
    if not state['frames']:
        return 'no_eligible_frame'
    if state['ambiguous']:
        return 'ambiguous_role_flags'
    if not state['a'] or not state['b']:
        return 'missing_a_or_b'
    if state['a'] != {'pedestrian'} or state['b'] != {'vehicle'}:
        return 'inconsistent_or_unexpected_roles'
    if state['pair'] is None:
        return 'no_unique_pair_in_same_frame'
    return None


def qa(vid, category, answer=None, ev=None, reason=None, question=None, index=1):
    result = {
        'qa_id': f'{vid}_{category}_{index:02d}', 'category': category,
        'question': question or QUESTIONS[category], 'answer': answer,
        'source': ['bbox'], 'is_valid': answer is not None,
        'input_type': 'video' if category == 'accident_participant' else 'frame',
        'evidence': ev,
    }
    if answer is None:
        result['exclusion_reason'] = reason or 'no_suitable_frame'
    return result


def build_record(row, state, prefix, split):
    vid = row['video_id']
    reason = role_reason(state)
    pairs = []
    if reason is None:
        pairs.append(qa(vid, 'accident_participant', '보행자와 차량입니다.', state['pair'][1]))
    else:
        pairs.append(qa(vid, 'accident_participant', reason=reason))
    general = state['general']
    if general is None:
        pairs.append(qa(vid, 'object_detection', reason='no_suitable_frame' if state['frames'] else 'no_eligible_frame'))
    else:
        answer, ev = general[1]
        pairs.append(qa(vid, 'object_detection', answer, ev))
    for index, cat, question in [
        (1, 'pedestrian', QUESTIONS['object_count']),
        (2, 'vehicle', '제시된 프레임에서 차량은 몇 대인가요?'),
    ]:
        selected = state['count_' + cat]
        if selected is None:
            pairs.append(qa(vid, 'object_count', reason='no_positive_count_frame' if state['frames'] else 'no_eligible_frame', question=question, index=index))
        else:
            question, answer, ev = selected[1]
            pairs.append(qa(vid, 'object_count', answer, ev, question=question, index=index))
    spatial = state['spatial']
    if reason is not None:
        pairs.append(qa(vid, 'spatial_relation', reason=reason))
    elif spatial is None:
        pairs.append(qa(vid, 'spatial_relation', reason='no_suitable_frame'))
    else:
        answer, ev = spatial[1]
        pairs.append(qa(vid, 'spatial_relation', answer, ev))
    return {'video_id': vid, 'group_id': row['group_id'],
            'video_path': str(PurePosixPath(prefix) / row['source_file']),
            'split': split, 'qa_pairs': pairs}


def run(data_dir, raw_dir, output_dir, split='train', prefix='videos', expected_size=None):
    manifest = {}
    for row in rows(data_dir / f'{split}_manifest.csv'):
        vid = row['video_id']
        if vid in manifest or row['final_split'] != split or row['retained'] != '1':
            raise ValueError(f'invalid_video_manifest: {vid}')
        if row['source_file'] != vid + '.mp4':
            raise ValueError(f'video_filename_mismatch: {vid}')
        manifest[vid] = row
    expected_size = SIZES[split] if expected_size is None else expected_size
    if len(manifest) != expected_size:
        raise ValueError(f'expected {expected_size} videos, got {len(manifest)}')
    states = defaultdict(new_state)
    stats, errors = Counter(), Counter()
    with ExitStack() as stack:
        cache = {}
        for row in rows(data_dir / f'{split}_bbox_manifest.csv'):
            if row['bbox_qa_eligible'] != '1' or row['status'] != 'PASS' or row['final_split'] != split:
                continue
            vid = row['video_id']
            if vid not in manifest or row['group_id'] != manifest[vid]['group_id']:
                raise ValueError(f'bbox_manifest_join_mismatch: {vid}')
            stats['eligible_frames'] += 1
            state = states[vid]
            path = raw_dir / row['label_zip_path']
            try:
                if path not in cache:
                    cache[path] = stack.enter_context(zipfile.ZipFile(path))
                with cache[path].open(row['label_file']) as f:
                    data = json.loads(f.read().decode('utf-8-sig'))
                objs, width = validate_frame(data, row)
            except (OSError, KeyError, ValueError, TypeError, zipfile.BadZipFile, RuntimeError) as exc:
                state['errors'] += 1
                stats['read_or_validation_errors'] += 1
                errors[f'{type(exc).__name__}: {exc}'] += 1
                continue
            analyze_frame(state, row, objs, width)
            stats['processed_frames'] += 1
            if stats['processed_frames'] % 10000 == 0:
                print('Processed:', stats['processed_frames'])
    records = [build_record(row, states[vid], prefix, split) for vid, row in sorted(manifest.items())]
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f'{split}_bbox_qa.jsonl'
    seen = set()
    count_stats = defaultdict(Counter)
    valid, invalid, exclusions = Counter(), Counter(), Counter()
    for record in records:
        for q in record['qa_pairs']:
            if q['qa_id'] in seen or q['is_valid'] != (q['answer'] is not None) or q['is_valid'] != (q['evidence'] is not None):
                raise ValueError(f'invalid_qa: {q["qa_id"]}')
            seen.add(q['qa_id'])
            if q['category'] == 'object_count':
                kind = 'pedestrian' if q['qa_id'].endswith('_01') else 'vehicle'
                count_stats[kind]['valid' if q['is_valid'] else 'invalid'] += 1
            if q['is_valid']:
                valid[q['category']] += 1
            else:
                invalid[q['category']] += 1
                exclusions[f'{q["category"]}: {q["exclusion_reason"]}'] += 1
    with target.open('w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    with target.open(encoding='utf-8') as f:
        if [json.loads(line) for line in f] != records:
            raise ValueError('saved_jsonl_validation_failed')
    summary = {'split': split, 'videos': len(records),
               'videos_with_processed_frames': sum(s['frames'] > 0 for s in states.values()),
               'eligible_frames': stats['eligible_frames'], 'processed_frames': stats['processed_frames'],
               'read_or_validation_errors': stats['read_or_validation_errors'],
               'qa_total': len(seen), 'qa_valid': sum(valid.values()), 'qa_invalid': sum(invalid.values()),
               'categories': {c: {'valid': valid[c], 'invalid': invalid[c]} for c in QUESTIONS},
               'count_by_class': {k: dict(v) for k, v in count_stats.items()},
               'exclusion_reasons': dict(exclusions), 'errors': dict(errors)}
    report = output_dir / f'{split}_bbox_qa_summary.json'
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Saved:', target, report)
    return records, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=os.environ.get('DATA_DIR'))
    parser.add_argument('--raw-dir', type=Path, default=os.environ.get('RAW_DIR'))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data' / 'qa_draft' / 'bbox_v2')
    parser.add_argument('--split', choices=SIZES, default='train')
    parser.add_argument('--video-prefix', default='videos')
    args = parser.parse_args()
    if args.data_dir is None or args.raw_dir is None:
        parser.error('set DATA_DIR and RAW_DIR or pass --data-dir and --raw-dir')
    run(args.data_dir, args.raw_dir, args.output_dir, args.split, args.video_prefix)


if __name__ == '__main__':
    main()
