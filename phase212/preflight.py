"""Before the first launch only. Preserve the original audit on subsequent invocations."""
from pathlib import Path
import json,re,hashlib
from . import WORK as root
root.mkdir(exist_ok=True,parents=True)
if not (root/'prior.json').exists():
    h={}; checked=0;found=[]
    for base in ('research','outputs','models','results','flight','training'):
        for p in Path(base).rglob('*'):
            if not p.is_file() or 'phase212' in p.parts or p.suffix in ('.lock','.tmp'):continue
            if p.name not in ('progress.json',):
                with p.open('rb') as f:h[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
            if p.suffix in ('.json','.csv','.md','.txt','.jsonl'):
                checked+=1
                if re.search(rb'(?<![\d.])52(?:[12]000\d\d|300\d{3})(?!\d)',p.read_bytes()):found.append(str(p))
    print(len(h),checked,found[:10],flush=True)
    (root/'seeds.json').write_text(json.dumps(dict(files=checked,matches=found)))
    (root/'prior.json').write_text(json.dumps(h))
