"""Read-only audit: image parent video IDs and exact-duplicate label conflicts."""
import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

VIDEO_FIELDS = ('accident_object', 'accident_place', 'accident_place_feature',
                'vehicle_a_progress_info', 'vehicle_b_progress_info',
                'traffic_accident_type', 'accident_negligence_rate')
MISSING = '<KEY_NOT_FOUND>'

def norm(s):
    return PurePosixPath(s.replace('\\', '/'))

def key(name):
    p = norm(name)
    return p.parent.name.casefold(), p.stem.casefold()

def video_id(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError('Missing/invalid video ID')
    return norm(s.strip()).stem.casefold()

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r.get(k, '') for k in fields} for r in rows)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, required=True)
    root = ap.parse_args().data_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    reports = root.parent / 'data_quality_reports'
    out = reports / 'duplicate_label_audit'
    out.mkdir(parents=True, exist_ok=True)
    members = read_csv(reports / 'duplicates' / 'duplicate_members.csv')
    prior_errors = read_csv(reports / 'duplicates' / 'duplicate_check_errors.csv')
    if prior_errors:
        raise RuntimeError('Previous duplicate audit has unresolved errors')
    archives = {}
    for p in root.rglob('*.zip'):
        if p.name.startswith(('TL_', 'VL_', 'TS_', 'VS_')) and ('_영상_' in p.name or '_이미지_' in p.name):
            if p.name in archives:
                raise RuntimeError(f'Duplicate ZIP name: {p.name}')
            archives[p.name] = p
    if not archives:
        raise RuntimeError('No dataset archives found')
    dup_lookup = defaultdict(lambda: defaultdict(list))
    for i, m in enumerate(members):
        label_zip = m['zip_name'][0] + 'L' + m['zip_name'][2:]
        dup_lookup[label_zip][key(m['file_name'])].append(i)
    values = {}
    errors = []
    stats = Counter()
    video_sources = defaultdict(Counter)
    image_ids = defaultdict(Counter)
    image_categories = defaultdict(set)
    folder_ids = defaultdict(set)
    folder_mismatches = []
    # Index actual video source IDs (not only video labels).
    for name, path in sorted(archives.items()):
        if not name.startswith(('TS_', 'VS_')) or '_영상_' not in name:
            continue
        split = 'train' if name.startswith('T') else 'validation'
        try:
            with zipfile.ZipFile(path) as z:
                for info in z.infolist():
                    if not info.is_dir() and norm(info.filename).suffix.lower() == '.mp4':
                        video_sources[video_id(info.filename)][split] += 1
                        stats['video_source_files'] += 1
        except Exception as e:
            errors.append(dict(zip_name=name, error=str(e)))
    for name, path in sorted(archives.items()):
        if not name.startswith(('TL_', 'VL_')):
            continue
        split = 'train' if name.startswith('T') else 'validation'
        kind = 'video' if '_영상_' in name else 'image'
        category = path.stem.split('_')[-1]
        print(f'{name}: scanning')
        try:
            with zipfile.ZipFile(path) as z:
                infos = [i for i in z.infolist() if not i.is_dir() and norm(i.filename).suffix.lower() == '.json']
                key_counts = Counter(key(i.filename) for i in infos)
                for info in infos:
                    stats[f'{kind}_labels_seen'] += 1
                    try:
                        with z.open(info) as f:
                            data = json.load(f)
                        if kind == 'video':
                            v = data['video']
                            vid = video_id(v['video_name'])
                            payload = {field: v.get(field, MISSING) for field in VIDEO_FIELDS}
                        else:
                            vid = video_id(data['video_file_name'])
                            image_ids[vid][split] += 1
                            image_categories[vid].add(category)
                            parent = norm(info.filename).parent.name.casefold()
                            folder_ids[parent].add(vid)
                            if parent != vid:
                                folder_mismatches.append(dict(split=split, zip_name=name, label_file=info.filename, folder_id=parent, video_id=vid))
                            # Objects compared without regard to list order; all object fields retained.
                            if not isinstance(data['objects'], list):
                                raise ValueError('objects is not a list')
                            payload = {'width': data['width'], 'height': data['height'],
                                       'objects': sorted(canonical(o) for o in data['objects'])}
                        stats[f'{kind}_labels_parsed'] += 1
                        indices = dup_lookup[name].get(key(info.filename), [])
                        if indices:
                            if key_counts[key(info.filename)] != 1 or len(indices) != 1:
                                raise ValueError('Ambiguous duplicate-member label key')
                            values[indices[0]] = (vid, payload)
                    except Exception as e:
                        errors.append(dict(zip_name=name, label_file=info.filename, error=f'{type(e).__name__}: {e}'))
        except Exception as e:
            errors.append(dict(zip_name=name, error=f'{type(e).__name__}: {e}'))
    all_ids = sorted(set(image_ids) | set(video_sources))
    links = []
    for vid in all_ids:
        im, vi = image_ids[vid], video_sources[vid]
        if not im:
            relation = 'VIDEO_ONLY'
        elif not vi:
            relation = 'IMAGE_ONLY'
        elif sum(vi.values()) != 1:
            relation = 'AMBIGUOUS_VIDEO_SOURCE'
        else:
            relation = 'MATCHED_VIDEO_ID'
        overlap = bool(im['train'] and im['validation'])
        # Any source video in one split with derived image labels in the other.
        cross = bool((vi['train'] and im['validation']) or (vi['validation'] and im['train']))
        links.append(dict(video_id=vid, train_images=im['train'], validation_images=im['validation'],
                          train_videos=vi['train'], validation_videos=vi['validation'],
                          image_categories=' | '.join(sorted(image_categories[vid])), relation=relation,
                          image_cross_split=int(overlap), video_image_cross_split=int(cross)))
        stats[relation] += 1
        stats['image_ids_cross_split'] += overlap
        stats['video_image_ids_cross_split'] += cross
    groups = defaultdict(list)
    details = []
    for i, m in enumerate(members):
        groups[m['group_id']].append(i)
        if i not in values:
            errors.append(dict(zip_name=m['zip_name'], label_file=m['file_name'], error='Duplicate member label not uniquely resolved'))
        vid, payload = values.get(i, ('', {}))
        details.append(dict(m, video_id=vid, label_values=canonical(payload)))
    audits = []
    for gid, indices in sorted(groups.items()):
        rows = [members[i] for i in indices]
        kind = rows[0]['data_type']
        resolved = [values[i] for i in indices if i in values]
        fields = VIDEO_FIELDS if kind == 'video' else ('width', 'height', 'objects')
        conflict = [f for f in fields if len({canonical(p.get(f, MISSING)) for _, p in resolved}) > 1]
        category_conflict = len({r['category'] for r in rows}) > 1
        # For video, missing and present are distinguished from conflicting present values.
        value_conflict = [f for f in fields if len({canonical(p.get(f)) for _, p in resolved if p.get(f, MISSING) not in (MISSING, None, '')}) > 1]
        missing_difference = [f for f in conflict if f not in value_conflict]
        status = ('UNRESOLVED' if len(resolved) != len(indices) else
                  'DIFFERENT' if conflict or category_conflict else 'SAME_CHECKED_FIELDS')
        audits.append(dict(group_id=gid, data_type=kind, cross_split=rows[0]['cross_split'],
                           file_count=len(rows), resolved_labels=len(resolved), status=status,
                           category_conflict=int(category_conflict), differing_fields=' | '.join(conflict),
                           conflicting_present_fields=' | '.join(value_conflict),
                           missing_only_differences=' | '.join(missing_difference),
                           video_ids=' | '.join(sorted({v for v, _ in resolved}))))
        stats[f'{kind}_duplicate_groups_{status}'] += 1
        stats[f'{kind}_duplicate_groups_category_conflict'] += category_conflict
    stats['unique_image_video_ids'] = len(image_ids)
    stats['unique_video_source_ids'] = len(video_sources)
    stats['image_folder_id_mismatches'] = len(folder_mismatches)
    stats['folders_with_multiple_video_ids'] = sum(len(v) > 1 for v in folder_ids.values())
    stats['errors'] = len(errors)
    save(out / 'video_image_links.csv', ['video_id','train_images','validation_images','train_videos','validation_videos','image_categories','relation','image_cross_split','video_image_cross_split'], links)
    save(out / 'duplicate_label_groups.csv', ['group_id','data_type','cross_split','file_count','resolved_labels','status','category_conflict','differing_fields','conflicting_present_fields','missing_only_differences','video_ids'], audits)
    save(out / 'duplicate_label_members.csv', ['group_id','data_type','split','category','zip_name','file_name','video_id','label_values'], details)
    save(out / 'folder_id_mismatches.csv', ['split','zip_name','label_file','folder_id','video_id'], folder_mismatches)
    save(out / 'audit_errors.csv', ['zip_name','label_file','error'], errors)
    save(out / 'audit_summary.csv', ['metric','count'], [dict(metric=k,count=v) for k,v in sorted(stats.items())])
    print('\n=== Duplicate label and video-image link audit ===')
    for k,v in sorted(stats.items()):
        print(f'{k:45} | {v:,}')
    print(f'\nReports: {out}')
    print('Read-only audit. No exclusions or split changes performed.')
    if errors:
        print('WARNING: audit incomplete; review audit_errors.csv')

if __name__ == '__main__':
    main()
