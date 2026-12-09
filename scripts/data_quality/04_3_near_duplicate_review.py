"""Build a local, offline review page for pHash candidates; no source edits.
Python 3.11+, OpenCV and NumPy. Review decisions can be downloaded as CSV.
"""
import argparse
import csv
import hashlib
import html
import json
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def key(row, side):
    return tuple(row[side+'_'+k] for k in ('split', 'zip_name', 'file_name'))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False).encode('utf-8')).hexdigest()[:24]


def thumbnails(path, member, out, n):
    # Same normalized positions and sequential decoding as 04_2.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        temp = Path(tmp) / 'sample.mp4'
        with zipfile.ZipFile(path) as z:
            with z.open(member) as src, temp.open('wb') as dst:
                shutil.copyfileobj(src, dst)
        cap = cv2.VideoCapture(str(temp))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or total < n:
                raise ValueError('Cannot open video or insufficient frames')
            targets = np.rint(np.linspace(.05*(total-1), .95*(total-1), n)).astype(int)
            wanted = {int(t): i for i, t in enumerate(targets)}
            for idx in range(int(targets[-1])+1):
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise ValueError(f'Decode stopped at {idx}')
                if idx not in wanted:
                    continue
                h, w = frame.shape[:2]
                scale = min(1, 480/w, 320/h)
                frame = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise ValueError('JPEG encoding failed')
                (out / f'{wanted[idx]}.jpg').write_bytes(buf.tobytes())
        finally:
            cap.release()


def esc(value):
    return html.escape(str(value), quote=True)


HEAD = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>유사 중복 영상 검토</title><style>
body{font:15px system-ui,sans-serif;background:#f2f4f7;color:#18212f;margin:20px auto;max-width:1450px;padding:0 15px} header{position:sticky;top:0;background:#f2f4f7;padding:10px 0;z-index:3} section{background:white;border:1px solid #d6dce5;border-radius:10px;padding:16px;margin:12px 0} .frames{display:flex;gap:8px;overflow-x:auto;margin:8px 0} figure{margin:0;min-width:205px;flex:1} img{width:100%;height:auto;display:block;background:#ddd} figcaption{font-size:12px;color:#435069} button,select,input{font:inherit;margin:4px;padding:6px} .name{overflow-wrap:anywhere} .warn{color:#a33} [hidden]{display:none!important} textarea{width:95%;max-width:800px;font:inherit} .sample{display:grid;grid-template-rows:auto auto;gap:6px} .meta{font-size:13px;color:#435069} </style><header><h1>유사 중복 영상 검토</h1><p>같은 사고 / 다른 사고 / 판단 보류를 선택하세요. 사진만으로 판단하기 어렵다면 원본 영상을 확인하세요. 원본 ZIP은 변경하지 않습니다.</p><label>필터 <select id="filter"><option value="all">전체</option><option value="cross">Cross-Split</option><option value="pending">미검토</option></select></label><button id="export">검토 결과 CSV 다운로드</button><label>기존 검토 CSV 불러오기 <input type="file" id="import" accept=".csv"></label><b id="progress"></b><p class="meta">브라우저 종료 전 CSV를 저장하세요. 자동 저장에 의존하지 않습니다. 여러 검토자가 같은 쌍을 검토한 경우 별도 파일로 보관하세요.</p></header>'''

JS = r'''<script>
const rows = JSON.parse(document.getElementById('pair-data').textContent);
const sections = [...document.querySelectorAll('section[data-id]')];
const map = new Map(sections.map(s=>[s.dataset.id,s]));
const decisions = ['PENDING','SAME_ACCIDENT','DIFFERENT','UNSURE'];
function update(){
 const filter=document.getElementById('filter').value;
 let count=0; for(const s of sections){const d=s.querySelector('select').value; if(d!=='PENDING') count++;
 s.hidden=(filter==='cross'&&s.dataset.cross!=='1')||(filter==='pending'&&d!=='PENDING');}
 document.getElementById('progress').textContent=` ${count}/${sections.length} 검토 입력`;
}
document.getElementById('filter').onchange=update;
for(const s of sections) s.querySelector('select').onchange=update;
function quote(v){return '"'+String(v??'').replaceAll('"','""')+'"';}
document.getElementById('export').onclick=()=>{
 const fields=['pair_id','cross_split','a_split','a_zip_name','a_file_name','b_split','b_zip_name','b_file_name','median_distance','matching_fraction','decision','note'];
 const data=rows.map(r=>{const s=map.get(r.pair_id);return {...r,decision:s.querySelector('select').value,note:s.querySelector('textarea').value};});
 const csv='\ufeff'+[fields.map(quote).join(','),...data.map(r=>fields.map(k=>quote(r[k])).join(','))].join('\r\n');
 const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'})); const a=document.createElement('a');a.href=url;a.download='near_duplicate_review_decisions.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
function parseCSV(t){let rows=[],row=[],v='',q=false;t=t.replace(/^\ufeff/,'');for(let i=0;i<t.length;i++){let c=t[i];if(q){if(c==='"'&&t[i+1]==='"'){v+='"';i++;}else if(c==='"')q=false;else v+=c;}else if(c==='"')q=true;else if(c===','){row.push(v);v='';}else if(c==='\n'){row.push(v.replace(/\r$/,''));rows.push(row);row=[];v='';}else if(c!=='\r')v+=c;}if(v||row.length){row.push(v);rows.push(row);}return rows;}
document.getElementById('import').onchange=async e=>{if(!e.target.files.length)return; const [head,...data]=parseCSV(await e.target.files[0].text());const k=head.indexOf('pair_id'),d=head.indexOf('decision'),n=head.indexOf('note');if(k<0||d<0){alert('pair_id / decision 열이 없습니다.');return;}let count=0;for(const r of data){const s=map.get(r[k]);if(!s||!decisions.includes(r[d])||r[d]==='PENDING')continue;s.querySelector('select').value=r[d];if(n>=0)s.querySelector('textarea').value=r[n]||'';count++;}update();alert(`${count}개 검토 결과를 불러왔습니다.`);};
update();</script></html>'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--all', action='store_true', help='Review all candidates; default is cross-split only')
    a = p.parse_args()
    root = a.data_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    base = root.parent / 'data_quality_reports' / 'near_duplicates'
    if read_csv(base / 'near_duplicate_errors.csv'):
        raise RuntimeError('Fingerprint audit contains errors')
    metrics = {r['metric']: r['count'] for r in read_csv(base/'near_duplicate_summary.csv')}
    n = int(metrics['samples'])
    rows = [r for r in read_csv(base/'near_duplicate_pairs.csv') if a.all or r['cross_split']=='1']
    out = base / ('review_all' if a.all else 'review_cross_split')
    out.mkdir(parents=True, exist_ok=True)
    cache = base / 'review_thumbnails'
    cache.mkdir(exist_ok=True)
    paths = {}
    for path in root.rglob('*.zip'):
        if path.name.startswith(('TS_', 'VS_')) and '_영상_' in path.name:
            if path.name in paths:
                raise RuntimeError(f'Ambiguous ZIP name: {path.name}')
            paths[path.name] = path
    unique = sorted({key(r,s) for r in rows for s in ('a','b')})
    ids, errors = {}, []
    for i,k in enumerate(unique, 1):
        print(f'[{i}/{len(unique)}] {k[2]}')
        try:
            path = paths[k[1]]
            # Include archive metadata and sample count to avoid stale reuse.
            st=path.stat()
            token=digest((k,n,st.st_size,st.st_mtime_ns))
            folder=cache/token
            folder.mkdir(exist_ok=True)
            if not all((folder/f'{j}.jpg').is_file() for j in range(n)):
                for f in folder.glob('*.jpg'): f.unlink()
                thumbnails(path,k[2],folder,n)
            ids[k]=token
        except Exception as e:
            errors.append(dict(split=k[0],zip_name=k[1],file_name=k[2],error=f'{type(e).__name__}: {e}'))
    parts=[HEAD]
    for i,r in enumerate(rows,1):
        ka,kb=key(r,'a'),key(r,'b')
        r['pair_id']=digest(sorted([ka,kb]))
        offset=int(r['offset'])
        pairs=[(j,j+offset) for j in range(n) if 0<=j+offset<n]
        # Five aligned frame pairs, distributed across all comparable positions.
        take=np.rint(np.linspace(0,len(pairs)-1,min(5,len(pairs)))).astype(int)
        r['review_ready']=int(ka in ids and kb in ids)
        parts.append(f'<section data-id="{r["pair_id"]}" data-cross="{esc(r["cross_split"])}"><h2>#{i} · {"Cross-Split" if r["cross_split"]=="1" else "Within-Split"}</h2><p>중앙 Hamming 거리: {esc(r["median_distance"])} / 유사 프레임 비율: {esc(r["matching_fraction"])} / offset: {offset}</p>')
        for side in ('a','b'):
            parts.append(f'<p class="name"><b>{side.upper()} · {esc(r[side+"_split"])}</b> · {esc(r[side+"_category"])} · {esc(r[side+"_file_name"])}</p>')
        if r['review_ready']:
            parts.append('<div class="frames">')
            for j in take:
                ia,ib=pairs[int(j)]
                parts.append('<figure class="sample">')
                for side,k,t in [('A',ka,ia),('B',kb,ib)]:
                    parts.append(f'<div><img loading="lazy" src="../review_thumbnails/{ids[k]}/{t}.jpg" alt="{side} sample {t+1}"><figcaption>{side} · 표본 {t+1}/{n}</figcaption></div>')
                parts.append('</figure>')
            parts.append('</div>')
        else:
            parts.append('<p class="warn">프레임 생성 실패 — 원본 확인 필요</p>')
        parts.append('<label>판정 <select><option value="PENDING">미검토</option><option value="SAME_ACCIDENT">동일 사고</option><option value="DIFFERENT">다른 사고</option><option value="UNSURE">판단 보류</option></select></label><br><textarea rows="2" placeholder="판단 근거 / 특이 사항"></textarea></section>')
    parts.append('<script type="application/json" id="pair-data">'+json.dumps(rows,ensure_ascii=False).replace('<','\\u003c')+'</script>')
    parts.append(JS)
    page=out/'index.html'
    page.write_text('\n'.join(parts), encoding='utf-8')
    fields=['pair_id','cross_split','a_split','a_zip_name','a_file_name','b_split','b_zip_name','b_file_name','median_distance','matching_fraction','review_ready','decision','note']
    write_csv(out/'review_template.csv',[dict(r,decision='PENDING',note='') for r in rows],fields)
    write_csv(out/'review_errors.csv',errors,['split','zip_name','file_name','error'])
    print(f'Pairs: {len(rows)} | Unique videos: {len(unique)} | Frame errors: {len(errors)}')
    print(f'Review-ready pairs: {sum(r["review_ready"] for r in rows)}')
    print(f'Open: {page}')
    print('Audit only. No source or split changes.')


if __name__=='__main__':
    main()
