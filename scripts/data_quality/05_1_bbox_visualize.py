"""Sample AI Hub XYWH annotations and summarize resolution conflicts. Read-only."""
import argparse
import csv
import html
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from PIL import Image, ImageDraw


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def render(im, objects, scale=(1, 1)):
    im = im.convert('RGB')
    W, H = im.size
    im.thumbnail((800, 450))
    sx, sy = im.width / W * scale[0], im.height / H * scale[1]
    draw = ImageDraw.Draw(im)
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        b = obj.get('bbox')
        if not isinstance(b, list) or len(b) != 4 or not all(type(v) in (int, float) and math.isfinite(v) for v in b):
            continue
        x, y, w, h = b
        if w <= 0 or h <= 0:
            continue
        a, bb, c, d = x*sx, y*sy, (x+w)*sx, (y+h)*sy
        if c <= 0 or d <= 0 or a >= im.width or bb >= im.height:
            continue
        a, bb, c, d = max(0,a), max(0,bb), min(im.width-1,c), min(im.height-1,d)
        if c <= a or d <= bb:
            continue
        role = 'A+B' if obj.get('isObjectA') is True and obj.get('isObjectB') is True else 'A' if obj.get('isObjectA') is True else 'B' if obj.get('isObjectB') is True else '-'
        color = {'A':'#ffcf33','B':'#46dcff','A+B':'#ff5555','-':'#5cf06e'}[role]
        draw.rectangle((a,bb,c,d), outline=color, width=2)
        label = f"{obj.get('category','?')} [{role}]".encode('ascii','replace').decode('ascii')
        draw.text((a,max(0,bb-12)),label,fill=color,stroke_width=1,stroke_fill='black')
    return im


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--per-category',type=int,default=5)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.per_category < 1: p.error('--per-category must be positive')
    root=a.data_root.resolve()
    reports=root.parent/'data_quality_reports'/'bbox'
    rows=read_csv(reports/'bbox_image_results.csv')
    if not rows: raise ValueError('Empty BBox report')
    out=reports/'visualization'; out.mkdir(parents=True,exist_ok=True)
    archives={}
    for z in root.rglob('*.zip'):
        if z.name in archives: raise ValueError(f'Duplicate ZIP name: {z.name}')
        archives[z.name]=z
    normal=defaultdict(list); mismatch=defaultdict(list)
    for r in rows:
        if r['status']=='PASS' and int(r['objects'])>0:
            normal[r['category']].append(r)
        if r['actual_width'] and r['actual_height'] and (r['width'],r['height'])!=(r['actual_width'],r['actual_height']):
            mismatch[(r['width'],r['height'],r['actual_width'],r['actual_height'])].append(r)
    rng=random.Random(a.seed)
    selected=[]
    for k,v in sorted(normal.items()):
        selected.extend(('PASS',r) for r in rng.sample(v,min(a.per_category,len(v))))
    # At most five most common resolution patterns, two samples each.
    for k,v in sorted(mismatch.items(),key=lambda kv:(-len(kv[1]),kv[0]))[:5]:
        selected.extend(('SIZE_MISMATCH',r) for r in rng.sample(v,min(2,len(v))))
    with (out/'resolution_mismatch_patterns.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['label_width','label_height','actual_width','actual_height','images'])
        for k,v in sorted(mismatch.items(),key=lambda kv:(-len(kv[1]),kv[0])):
            w.writerow([*k,len(v)])
    parts=['<!doctype html><html lang="ko"><meta charset="utf-8"><title>BBox audit samples</title><style>body{font-family:system-ui;max-width:1500px;margin:24px auto;padding:0 15px}article{border-bottom:1px solid #aaa;padding:16px 0}.pair{display:flex;gap:12px;flex-wrap:wrap}.pair figure{margin:0;flex:1;min-width:280px}img{max-width:100%;height:auto}small{overflow-wrap:anywhere}</style><h1>BBox 샘플 검사</h1><p>노랑 A / 하늘색 B / 초록 기타 / 빨강 A+B. 스케일 적용 결과는 비교용이며 보정 확정이 아닙니다.</p>']
    errors=[]; counts=Counter()
    with ExitStack() as stack:
        opened={}
        def zf(name):
            if name not in opened: opened[name]=stack.enter_context(zipfile.ZipFile(archives[name]))
            return opened[name]
        for i,(kind,r) in enumerate(selected,1):
            try:
                with zf(r['label_zip']).open(r['label_file']) as f: data=json.load(f)
                with zf(r['source_zip']).open(r['source_file']) as f, Image.open(f) as src: im=src.convert('RGB')
                W,H=im.size
                if (W,H)!=(int(r['actual_width']),int(r['actual_height'])): raise ValueError('Report and source size differ')
                objects=data['objects']; raw=f'{i:03d}_raw.jpg'; render(im,objects).save(out/raw,quality=88)
                heading=html.escape(f"{i}. {kind} | {r['category']} | {r['split']}")
                details=html.escape(f"{r['video_id']} / frame {r['frame_number']} | label {r['width']}x{r['height']} | actual {W}x{H}")
                figures=f'<figure><figcaption>원본 좌표</figcaption><img loading="lazy" src="{raw}"></figure>'
                if kind=='SIZE_MISMATCH' and type(data.get('width')) is int and type(data.get('height')) is int and data['width']>0 and data['height']>0:
                    scaled=f'{i:03d}_scaled.jpg'; render(im,objects,(W/data['width'],H/data['height'])).save(out/scaled,quality=88)
                    figures+=f'<figure><figcaption>비례 스케일 가설 (미검증)</figcaption><img loading="lazy" src="{scaled}"></figure>'
                parts.append(f'<article><h3>{heading}</h3><small>{details}</small><div class="pair">{figures}</div></article>'); counts[kind]+=1
            except Exception as e: errors.append((r['label_zip'],r['label_file'],str(e)))
    parts.append('</html>'); (out/'index.html').write_text('\n'.join(parts),encoding='utf-8')
    with (out/'visualization_errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['label_zip','label_file','error']); w.writerows(errors)
    print(f"PASS samples: {counts['PASS']}\nSize mismatch samples: {counts['SIZE_MISMATCH']}\nErrors: {len(errors)}")
    print('Top resolution mismatch patterns:')
    for k,v in sorted(mismatch.items(),key=lambda kv:-len(kv[1]))[:10]: print(f'{k[0]}x{k[1]} -> {k[2]}x{k[3]} | {len(v):,}')
    print(f'Reports: {out}\nRead-only; no coordinates changed.')

if __name__=='__main__': main()
