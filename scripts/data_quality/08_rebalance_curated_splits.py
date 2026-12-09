"""Rebalance existing curated manifests and validate membership. Python 3.11+, stdlib only."""
import argparse
import csv
import json
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

SPLITS = ('train', 'validation', 'test')
RATIOS = (.8, .1, .1)
QA = ('scene_qa', 'factor_qa', 'type_qa', 'fault_qa', 'collision_time_qa')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)

def save(p, fields, rows):
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def unique(rows, key):
    result = {}
    for r in rows:
        k = key(r)
        require(k not in result, f'Duplicate key: {k}')
        result[k] = r
    return result

def partition(groups, protected, seed):
    # Balanced group counts, video counts, QA eligibility and category counts.
    cats = sorted({r['category'] for rows in groups.values() for r in rows})
    ids = sorted(groups)
    vec = []
    for g in ids:
        rows = groups[g]; c = Counter(r['category'] for r in rows)
        vec.append([1, len(rows), sum(int(r['fault_qa_eligible']) for r in rows),
                    sum(int(r['type_qa_eligible']) for r in rows), *[c[k] for k in cats]])
    totals = [sum(v[k] for v in vec) for k in range(len(vec[0]))]
    targets = [[n * p for n in totals] for p in RATIOS]
    weights = [8, 8, 3, 1, *[1]*len(cats)]
    weights = [[w / max(t, 1)**2 for w,t in zip(weights, ts)] for ts in targets]
    rng = random.Random(seed); n = len(ids); best = None
    eligible = [i for i,g in enumerate(ids) if g not in protected]
    require(n >= 3 and eligible, 'Not enough groups for protected test split')
    for _ in range(8):
        order = list(range(n)); rng.shuffle(order)
        # Start with random group-balanced allocation, not large groups first.
        test_n = max(1, min(round(n*.1), len(eligible), n-2))
        test = set(rng.sample(eligible, test_n))
        rem = [i for i in order if i not in test]
        val = set(rem[:max(1,min(round(n*.1),len(rem)-1))])
        a = [2 if i in test else 1 if i in val else 0 for i in range(n)]
        bins = [[0]*len(totals) for _ in SPLITS]
        for i,s in enumerate(a):
            for k,x in enumerate(vec[i]): bins[s][k] += x
        def cost(s, k, x): return weights[s][k]*(x-targets[s][k])**2
        def delta(s,t,d):
            return sum(cost(s,k,bins[s][k]-x)-cost(s,k,bins[s][k])+cost(t,k,bins[t][k]+x)-cost(t,k,bins[t][k]) for k,x in enumerate(d) if x)
        def apply(s,t,d):
            for k,x in enumerate(d): bins[s][k]-=x; bins[t][k]+=x
        for _pass in range(12):
            changed = False; rng.shuffle(order)
            for i in order:
                s=a[i]
                if bins[s][0]<=1: continue
                options=[t for t in range(3) if t!=s and (t!=2 or ids[i] not in protected)]
                if not options: continue
                t=min(options,key=lambda t:delta(s,t,vec[i]))
                if delta(s,t,vec[i]) < -1e-12:
                    apply(s,t,vec[i]); a[i]=t; changed=True
            for _trial in range(4*n):
                i,j=rng.randrange(n),rng.randrange(n); s,t=a[i],a[j]
                if s==t or (t==2 and ids[i] in protected) or (s==2 and ids[j] in protected): continue
                d=[x-y for x,y in zip(vec[i],vec[j])]
                if delta(s,t,d)<-1e-12:
                    apply(s,t,d); a[i],a[j]=t,s; changed=True
            if not changed: break
        score=sum(cost(s,k,x) for s,b in enumerate(bins) for k,x in enumerate(b))
        if best is None or score<best[0]: best=(score,a[:])
    return {g:SPLITS[s] for g,s in zip(ids,best[1])}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--skip-zip-check', action='store_true', help='Skip verification of actual ZIP member paths (not recommended).')
    a=p.parse_args(); root=a.data_root.resolve(); reports=root.parent/'data_quality_reports'
    src=reports/'curated'; out=reports/'curated_balanced'
    require(root.is_dir(), f'Missing data root: {root}')
    require(not out.exists(), f'Output already exists: {out}. Rename it before rerunning.')
    vf, videos=read(src/'master_manifest.csv'); imf, images=read(src/'image_master_manifest.csv')
    vm=unique(videos,lambda r:r['video_id']); unique(images,lambda r:(r['source_zip_path'],r['source_file']))
    kept=[r for r in videos if r['retained']=='1']; bbox=[r for r in images if r['bbox_qa_eligible']=='1']
    require(kept and bbox,'Missing retained data')
    groups=defaultdict(list)
    for r in kept: groups[r['group_id']].append(r)
    protected={r['group_id'] for r in videos if r['original_split']=='validation'}
    def summary():
        rows=[]
        for s in SPLITS:
            vs=[r for r in kept if r['final_split']==s]; ims=[r for r in bbox if r['final_split']==s]
            stats={'videos':len(vs),'groups':len({r['group_id'] for r in vs}),'bbox_images':len(ims)}
            stats.update({q:sum(int(r[q+'_eligible']) for r in vs) for q in QA})
            stats.update({'category:'+c:n for c,n in sorted(Counter(r['category'] for r in vs).items())})
            rows.extend(dict(split=s,metric=k,count=n) for k,n in stats.items())
        return rows
    before=summary()
    print('Optimizing group allocation ...',flush=True)
    assignment=partition(groups,protected,a.seed)
    for r in videos: r['split']=r['final_split']=assignment.get(r['group_id'],'')
    for r in images:
        v=vm.get(r['video_id']); r['split']=r['final_split']=v['final_split'] if v else ''
    # Check every retained row, known graph edge and group constraint.
    require(set(assignment.values())==set(SPLITS),'Empty split')
    require(not any(assignment.get(g)=='test' for g in protected),'Original validation group in test')
    for r in kept:
        require(r['final_split'] in SPLITS and not r['exclusion_reason'],'Retained video invalid')
        require(all(r[q+'_eligible'] in ('0','1') for q in QA),'Invalid QA flag')
        if r['fault_qa_eligible']=='1':
            x,y=float(r['original_fault_a']),float(r['original_fault_b'])
            require(0<=x<=100 and 0<=y<=100 and abs(x+y-100)<1e-8,'Invalid eligible fault pair')
    for r in bbox:
        v=vm.get(r['video_id'])
        require(v and v['retained']=='1' and r['group_id']==v['group_id'] and r['final_split']==v['final_split'] and not r['exclusion_reason'] and r['status']=='PASS','Invalid retained BBox row')
    for rows in (kept,bbox):
        keys=[r['exact_group'] for r in rows if r['exact_group']]
        require(len(keys)==len(set(keys)),'Exact duplicate retained')
    unique(bbox,lambda r:(r['video_id'],int(r['frame_number'])))
    _,links=read(src/'group_links.csv')
    for r in links:
        require(vm[r['video_a']]['group_id']==vm[r['video_b']]['group_id'],'Known duplicate edge crosses groups')
    labels=[]
    with (src/'refined_labels.jsonl').open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip(): labels.append(json.loads(line))
    lm=unique(labels,lambda r:r['video_id'])
    require(set(lm)=={r['video_id'] for r in kept},'Refined label coverage mismatch')
    for r in kept:
        l=lm[r['video_id']]; require(l['group_id']==r['group_id'],'Refined label group mismatch')
        require(all(str(l['eligibility'][q+'_eligible'])==r[q+'_eligible'] for q in QA),'Refined label eligibility mismatch')
        l['split']=r['final_split']
    if not a.skip_zip_check:
        print('Checking retained ZIP member paths (no extraction) ...',flush=True)
        needed=defaultdict(set)
        for r in kept+bbox:
            needed[r['source_zip_path']].add(r['source_file'].replace('\\','/'))
            needed[r['label_zip_path']].add(r['label_file'].replace('\\','/'))
        for rel,names in sorted(needed.items()):
            path=(root/rel).resolve(); require(path.is_relative_to(root),f'Unsafe archive path: {rel}')
            with ZipFile(path) as z:
                existing={x.filename.replace('\\','/') for x in z.infolist() if not x.is_dir()}
            require(names<=existing,f'Missing ZIP members in {rel}: {list(sorted(names-existing))[:3]}')
    after=summary()
    # Publish atomically in new directory. Never overwrite curated.
    stage=Path(tempfile.mkdtemp(prefix='curated_balanced_tmp_',dir=reports))
    try:
        save(stage/'master_manifest.csv',vf,videos); save(stage/'image_master_manifest.csv',imf,images)
        for s in SPLITS:
            save(stage/f'{s}_manifest.csv',vf,[r for r in kept if r['final_split']==s])
            save(stage/f'{s}_bbox_manifest.csv',imf,[r for r in bbox if r['final_split']==s])
        save(stage/'excluded_videos.csv',vf,[r for r in videos if r['retained']!='1'])
        save(stage/'excluded_bbox_images.csv',imf,[r for r in images if r['bbox_qa_eligible']!='1'])
        gf,gr=read(src/'accident_groups.csv')
        for r in gr: r['final_split']=vm[r['video_id']]['final_split']
        save(stage/'accident_groups.csv',gf,gr)
        for name in ('group_links.csv','exclusion_summary.csv'): shutil.copy2(src/name,stage/name)
        with (stage/'refined_labels.jsonl').open('w',encoding='utf-8') as f:
            for r in labels: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        save(stage/'curation_summary.csv',['split','metric','count'],after)
        compare=[dict(phase=phase,**r) for phase,rows in [('before',before),('after',after)] for r in rows]
        save(stage/'split_balance_comparison.csv',['phase','split','metric','count'],compare)
        (stage/'validation_report.json').write_text(json.dumps(dict(status='PASS',seed=a.seed,retained_videos=len(kept),retained_bbox_images=len(bbox),retained_groups=len(groups),known_edges=len(links),protected_test_groups=len(protected),zip_member_paths_checked=not a.skip_zip_check,limitations=['No new visual duplicate detection','No media decoding or semantic annotation verification']),indent=2),encoding='utf-8')
        stage.rename(out)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    for s in SPLITS:
        print(f'\n=== {s} ===')
        for r in after:
            if r['split']==s: print(f"{r['metric']:35} | {r['count']:,}")
    print(f'\nRetained videos: {len(kept):,}; BBox images: {len(bbox):,}; groups: {len(groups):,}')
    print('Group, known-edge, exact-duplicate, parent split, QA and label checks: PASS')
    print('ZIP member paths: '+('SKIPPED' if a.skip_zip_check else 'PASS'))
    print(f'Reports: {out}\nOriginal curated manifests and source ZIPs unchanged.')

if __name__=='__main__': main()
