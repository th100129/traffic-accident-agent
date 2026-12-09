"""Build deterministic video-centric manifests from data-quality audit CSVs.
Python 3.11+, standard library only. Never extracts, deletes or changes source files.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

SPLITS = ('train', 'validation', 'test')
RATIOS = dict(zip(SPLITS, (.8, .1, .1)))
FACTORS = ('accident_place', 'accident_place_feature', 'vehicle_a_progress_info', 'vehicle_b_progress_info')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def norm(s):
    return s.replace('\\', '/')


def vid(s):
    return PurePosixPath(norm(s)).stem.casefold()


def key(r, prefix=''):
    return (r[prefix+'split'], r[prefix+'zip_name'], norm(r[prefix+'file_name']))


def image_key(r):
    return (r['split'], r['source_zip'], norm(r['source_file']))


def unique(rows, fn):
    out = {}
    for r in rows:
        k = fn(r)
        if k in out:
            raise ValueError(f'Duplicate key: {k}')
        out[k] = r
    return out


class UnionFind:
    def __init__(self, items):
        self.parent = {i:i for i in items}
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, a, b):
        a,b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a,b)] = min(a,b)


def partition(groups, videos, original_val_groups, seed):
    """Greedy group-stratified assignment, multiple deterministic restarts.
    Test never receives a group containing an original Validation video.
    Targets refer to retained video count, category and eligible fault QA count.
    """
    counts = {}
    for g, ids in groups.items():
        c = Counter({'TOTAL':len(ids)})
        for i in ids:
            r = videos[i]
            c['cat:'+r['category']] += 1
            c['FAULT_QA'] += int(r['fault_qa_eligible'])
        counts[g] = c
    totals = sum(counts.values(), Counter())
    if len(groups) < 3 or not (set(groups)-original_val_groups):
        raise ValueError('Not enough independent groups for 3 splits with protected test. No manifests published.')
    def loss(bins):
        v = 0.
        for s in SPLITS:
            for k,n in totals.items():
                target = n * RATIOS[s]
                weight = 4 if k == 'TOTAL' else 2 if k == 'FAULT_QA' else 1
                v += weight * ((bins[s][k]-target)/max(target, 1))**2
        return v
    best = None
    rng = random.Random(seed)
    for _ in range(48):
        order = list(groups); rng.shuffle(order)
        order.sort(key=lambda g: -len(groups[g]))
        bins = {s:Counter() for s in SPLITS}; assignment = {}
        for g in order:
            allowed = [s for s in SPLITS if s != 'test' or g not in original_val_groups]
            def cost(s):
                trial = dict(bins); trial[s] = bins[s] + counts[g]
                return loss(trial)
            s = min(allowed, key=lambda s:(cost(s), SPLITS.index(s)))
            assignment[g] = s; bins[s].update(counts[g])
        if any(not bins[s]['TOTAL'] for s in SPLITS):
            continue
        score = loss(bins)
        if best is None or score < best[0]: best = (score, assignment)
    if best is None:
        raise ValueError('Could not form 3 nonempty splits; inspect group sizes or revise split policy.')
    return best[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--review-csv', type=Path, help='Optional existing near-duplicate review decisions; unreviewed pairs stay grouped.')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args(); root = a.data_root.resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    reports = root.parent/'data_quality_reports'
    def load(s): return read(reports/s)
    for s in ('duplicates/duplicate_check_errors.csv', 'duplicate_label_audit/audit_errors.csv',
              'near_duplicates/near_duplicate_errors.csv', 'bbox/bbox_archive_errors.csv'):
        if load(s): raise ValueError(f'Unresolved upstream audit errors: {s}')
    normalized = unique(load('normalized_labels/normalized_video_labels.csv'), lambda r:vid(r['video_id']))
    source_rows = load('near_duplicates/video_fingerprints.csv') + load('near_duplicates/integrity_skipped.csv')
    source = unique(source_rows, lambda r:vid(r['video_id']))
    source_keys = unique(source_rows, key)
    if not source or source.keys() != normalized.keys(): raise ValueError('Video source/label coverage mismatch')
    bad = {key(r) for r in load('excluded_videos.csv')}
    if bad != {key(source[i]) for i,r in normalized.items() if r['integrity_excluded']=='1'}:
        raise ValueError('Integrity exclusion mismatch')
    images = load('bbox/bbox_image_results.csv')
    image_index = unique(images, image_key)
    if not images: raise ValueError('No image audit rows')
    bbox_count = Counter(vid(r['video_id']) for r in images if r['status']=='PASS' and int(r['objects'])>0)
    archives = {}
    for f in root.rglob('*.zip'):
        if f.name in archives: raise ValueError(f'Duplicate ZIP basename: {f.name}')
        archives[f.name] = f.relative_to(root).as_posix()
    def archive_path(name): return archives[name]
    dup = defaultdict(list)
    for r in load('duplicates/duplicate_members.csv'): dup[r['group_id']].append(r)
    audits = unique(load('duplicate_label_audit/duplicate_label_groups.csv'), lambda r:r['group_id'])
    if dup.keys()!=audits.keys(): raise ValueError('Exact duplicate audit coverage mismatch')
    uf = UnionFind(source); video_exact = {}; image_exact = {}; conflicts = set(); representatives = {}
    edge_rows=[]
    def join(ids, reason, ref):
        ids=sorted(set(ids))
        for i in ids[1:]:
            uf.union(ids[0],i)
            edge_rows.append(dict(video_a=ids[0],video_b=i,reason=reason,reference=ref))
    for gid, rows in sorted(dup.items()):
        if rows[0]['data_type']=='video':
            ids=[vid(source_keys[key(r)]['video_id']) for r in rows]
            join(ids,'EXACT_VIDEO',gid)
            for i in ids: video_exact[i]=gid
            # Audit used legacy aliases; compare normalized values as well.
            vs=[normalized[i] for i in ids]
            fields=('category',*FACTORS,'original_type')
            conflict = any(len({r[f] for r in vs})>1 for f in fields)
            pairs={(r['original_fault_a'],r['original_fault_b']) for r in vs if r['pair_status']=='VALID_PAIR'}
            legacy={r['legacy_fault_unknown_party'] for r in vs if r['legacy_fault_unknown_party']!=''}
            conflict |= len(pairs)>1 or len(legacy)>1 or bool(audits[gid]['conflicting_present_fields']) or audits[gid]['category_conflict']=='1' or audits[gid]['status']=='UNRESOLVED'
            if conflict: conflicts.update(ids)
            healthy=[i for i in ids if key(source[i]) not in bad]
            if healthy:
                # Exact bytes: prefer valid QA, then more usable linked frames, then stable ID.
                rep=min(healthy,key=lambda i:(-int(normalized[i]['conservative_fault_qa_candidate']),-bbox_count[i],i))
                for i in ids: representatives[i]=rep
        else:
            rows_im=[image_index[key(r)] for r in rows]
            for r in rows_im: image_exact[image_key(r)] = gid
            # Conservative leakage constraint even for a single exact shared frame.
            # Could over-group unrelated accidents; never calls these verified accidents.
            ids=[vid(r['video_id']) for r in rows_im if vid(r['video_id']) in source]
            join(ids,'EXACT_IMAGE_LINK',gid)
    pairs = load('near_duplicates/near_duplicate_pairs.csv')
    def pairkey(r): return tuple(sorted((key(r,'a_'),key(r,'b_'))))
    pi = unique(pairs, pairkey)
    review_path=a.review_csv or reports/'near_duplicates'/'near_duplicate_review_cross_split.csv'
    review={}
    if a.review_csv and not review_path.is_file(): raise FileNotFoundError(review_path)
    if review_path.is_file():
        review=unique(read(review_path),pairkey)
        if not review.keys() <= pi.keys(): raise ValueError('Review CSV contains unknown candidate pairs')
    for k,r in pi.items():
        decision=review.get(k,{}).get('decision','PENDING')
        if decision not in ('SAME_ACCIDENT','DIFFERENT','UNSURE','PENDING'): raise ValueError(f'Unknown review decision {decision}')
        if decision=='DIFFERENT': continue
        ids=[vid(source_keys[q]['video_id']) for q in k]
        join(ids,'REVIEWED_SAME_ACCIDENT' if decision=='SAME_ACCIDENT' else 'PHASH_CANDIDATE',str(k))
    components=defaultdict(list)
    for i in sorted(source): components[uf.find(i)].append(i)
    group_ids={i:f'G{n:04d}' for n,(_,ids) in enumerate(sorted(components.items()),1) for i in ids}
    original_val_groups={group_ids[i] for i,r in source.items() if r['split']=='validation'}
    videos={}; kept_groups=defaultdict(list)
    for i in sorted(source):
        r=normalized[i]; s=source[i]; rep=representatives.get(i,i)
        if r['split'] != s['split'] or r['category'] != s['category']:
            raise ValueError(f'Video source/label metadata mismatch: {i}')
        reason='DAMAGED_VIDEO' if key(s) in bad else 'EXACT_DUPLICATE_VIDEO' if i!=rep else ''
        keep=not reason; conflict=i in conflicts
        factors_ok=r['category_check']=='MATCH' and all(r[f].isdigit() and 0<=int(r[f])<=lim for f,lim in zip(FACTORS,(14,60,179,173)))
        row=dict(r, video_id=i, original_split=s['split'], source_zip=s['zip_name'], source_file=s['file_name'],
                 source_zip_path=archive_path(s['zip_name']),label_zip_path=archive_path(r['label_zip']),
                 group_id=group_ids[i], exact_group=video_exact.get(i,''), representative_id=rep,
                 retained=int(keep), exclusion_reason=reason, exact_label_conflict=int(conflict),
                 scene_qa_eligible=int(keep), factor_qa_eligible=int(keep and factors_ok and not conflict),
                 type_qa_eligible=int(keep and factors_ok and not conflict and r['type_comparison']=='MATCH' and r['type_scope']=='IN_SCOPE'),
                 fault_qa_eligible=int(keep and not conflict and r['conservative_fault_qa_candidate']=='1'),
                 collision_time_qa_eligible=0, final_split='')
        videos[i]=row
        if keep: kept_groups[row['group_id']].append(i)
    assignment=partition(kept_groups,videos,original_val_groups,a.seed)
    for r in videos.values(): r['final_split']=assignment.get(r['group_id'],'')
    imrows=[]; candidates=defaultdict(list)
    for r in images:
        i=vid(r['video_id']); v=videos.get(i); g=image_exact.get(image_key(r),'')
        reason=''
        if not v: reason='IMAGE_ONLY_ID'
        elif not v['retained']: reason='PARENT_'+v['exclusion_reason']
        elif r['status']!='PASS': reason='BBOX_'+r['status']
        elif int(r['objects'])==0: reason='EMPTY_OBJECTS'
        elif g and audits[g]['status']!='SAME_CHECKED_FIELDS': reason='EXACT_IMAGE_LABEL_CONFLICT'
        row=dict(r,video_id=i,original_split=r['split'],final_split=v['final_split'] if v else '',
                 group_id=v['group_id'] if v else '',exact_group=g,source_zip_path=archive_path(r['source_zip']),
                 label_zip_path=archive_path(r['label_zip']),bbox_qa_eligible=int(not reason),exclusion_reason=reason)
        imrows.append(row)
        if not reason and g: candidates[g].append(row)
    for g, rows in candidates.items():
        rows.sort(key=lambda r:(SPLITS[::-1].index(r['final_split']),r['video_id'],image_key(r)))
        for r in rows[1:]: r.update(bbox_qa_eligible=0,exclusion_reason='EXACT_DUPLICATE_IMAGE')
    by_frame=defaultdict(list)
    for r in imrows:
        if r['bbox_qa_eligible']:
            try: n=int(r['frame_number']); assert n>=0
            except (ValueError,AssertionError):
                r.update(bbox_qa_eligible=0,exclusion_reason='INVALID_FRAME_NUMBER'); continue
            by_frame[(r['video_id'],n)].append(r)
    for rows in by_frame.values():
        if len(rows)>1:
            for r in rows: r.update(bbox_qa_eligible=0,exclusion_reason='AMBIGUOUS_FRAME_NUMBER')
    final_v=[r for r in videos.values() if r['retained']]
    final_i=[r for r in imrows if r['bbox_qa_eligible']]
    def require(ok, msg):
        if not ok: raise RuntimeError(msg)
    require(all(r['final_split'] in SPLITS for r in final_v+final_i),'Unassigned retained data')
    require(all(r['final_split']==videos[r['video_id']]['final_split'] for r in final_i),'Image-parent split mismatch')
    require(not any(r['group_id'] in original_val_groups for r in final_v if r['final_split']=='test'),'Original validation group in test')
    for rows in (final_v,final_i):
        groups=defaultdict(set)
        for r in rows: groups[r['group_id']].add(r['final_split'])
        require(all(len(v)==1 for v in groups.values()),'Group crosses splits')
        exact=[r['exact_group'] for r in rows if r['exact_group']]
        require(len(exact)==len(set(exact)),'Exact duplicate retained')
    # Use final split as the standard split column; original_split preserves ZIP origin.
    for r in list(videos.values())+imrows: r['split']=r['final_split']
    out=reports/'curated'; out.mkdir(parents=True,exist_ok=True)
    vfields=list(final_v[0]); ifields=list(imrows[0])
    save(out/'master_manifest.csv',list(videos.values()),vfields)
    save(out/'image_master_manifest.csv',imrows,ifields)
    for s in SPLITS:
        save(out/f'{s}_manifest.csv',[r for r in final_v if r['final_split']==s],vfields)
        save(out/f'{s}_bbox_manifest.csv',[r for r in final_i if r['final_split']==s],ifields)
    save(out/'excluded_videos.csv',[r for r in videos.values() if not r['retained']],vfields)
    save(out/'excluded_bbox_images.csv',[r for r in imrows if not r['bbox_qa_eligible']],ifields)
    save(out/'accident_groups.csv',[dict(group_id=r['group_id'],video_id=r['video_id'],original_split=r['original_split'],final_split=r['final_split'],retained=r['retained'],representative_id=r['representative_id']) for r in videos.values()])
    save(out/'group_links.csv',edge_rows,['video_a','video_b','reason','reference'])
    summary=[]
    for s in SPLITS:
        vr=[r for r in final_v if r['final_split']==s]; ir=[r for r in final_i if r['final_split']==s]
        stats=dict(videos=len(vr),groups=len({r['group_id'] for r in vr}),bbox_images=len(ir),scene_qa=sum(r['scene_qa_eligible'] for r in vr),factor_qa=sum(r['factor_qa_eligible'] for r in vr),type_qa=sum(r['type_qa_eligible'] for r in vr),fault_qa=sum(r['fault_qa_eligible'] for r in vr))
        print(f'\n=== {s} ===')
        for k,n in stats.items(): print(f'{k:25} | {n:,}'); summary.append(dict(split=s,metric=k,count=n))
        for cat,n in sorted(Counter(r['category'] for r in vr).items()):
            print(f'category: {cat} | {n}'); summary.append(dict(split=s,metric='category:'+cat,count=n))
    save(out/'curation_summary.csv',summary)
    exclusions=[dict(data_type=kind,reason=reason,count=n) for kind,rows in [('video',videos.values()),('bbox_image',imrows)] for reason,n in sorted(Counter(r['exclusion_reason'] for r in rows if r['exclusion_reason']).items())]
    save(out/'exclusion_summary.csv',exclusions,['data_type','reason','count'])
    with (out/'refined_labels.jsonl').open('w',encoding='utf-8') as f:
        for r in final_v:
            fields=('original_type','original_fault_a','original_fault_b','legacy_fault_unknown_party','pdf_type','pdf_fault_a','pdf_fault_b',*FACTORS)
            val=lambda k: json.loads(r[k]) if r[k] else None
            f.write(json.dumps(dict(video_id=r['video_id'],group_id=r['group_id'],split=r['final_split'],original_label={k:val(k) for k in fields if not k.startswith('pdf_')},reference_label={k:val(k) for k in fields if k.startswith('pdf_')},label_source={k:r.get(k,'') for k in ('type_source','fault_a_source','fault_b_source','label_zip','label_file')},eligibility={k:r[k] for k in ('scene_qa_eligible','factor_qa_eligible','type_qa_eligible','fault_qa_eligible','collision_time_qa_eligible')}),ensure_ascii=False)+'\n')
    print(f'\nRetained videos: {len(final_v)}/{len(videos)}; retained BBox images: {len(final_i)}/{len(imrows)}')
    print(f'Groups: {len(kept_groups)}; largest retained group: {max(map(len,kept_groups.values()))}; review rows: {len(review)}')
    print('Exclusion reasons:')
    for r in exclusions: print(r)
    print(f'Reports: {out}\nSource ZIPs unchanged. Group constraints checked; missed visual duplicates remain possible.')

if __name__=='__main__': main()
