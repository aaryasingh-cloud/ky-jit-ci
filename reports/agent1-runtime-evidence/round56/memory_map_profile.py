#!/usr/bin/env python3
"""Profile fresh VM-only process RSS and large anonymous mappings. Read-only."""
from pathlib import Path
import subprocess,time,re,json,hashlib,statistics
r=Path('/root/extraction/dataset/data/ky-jit/ir')
e=r/'reports/agent1-runtime-evidence/round56'
bins={'round54':r/'reports/agent1-runtime-evidence/round54-physical-ordinary/pinned-round54-vm-cli','round55':r/'reports/agent1-runtime-evidence/round55-physical-vm-ordinary/pinned-round55-vm-cli'}
script=r/'reports/agent1-runtime-evidence/round55-independent-validation/identity500k.js'
def mem(pid):
    try:
        text=Path(f'/proc/{pid}/status').read_text()
        return int(re.search(r'^VmRSS:\s+(\d+)\s+kB',text,re.M).group(1))
    except (OSError,AttributeError):return None
def mappings(pid):
    try:
        source=Path(f'/proc/{pid}/smaps').read_text()
    except OSError: return []
    blocks=re.split(r'(?=^[0-9a-f]+-[0-9a-f]+\s)',source,flags=re.M)
    out=[]
    for b in blocks:
        if not re.match(r'^[0-9a-f]+-[0-9a-f]+',b):continue
        head=b.splitlines()[0].split()
        try:
            size=int(re.search(r'^Size:\s+(\d+) kB',b,re.M).group(1))
            rss=int(re.search(r'^Rss:\s+(\d+) kB',b,re.M).group(1))
        except AttributeError:continue
        if rss>=1024 or size>=16384:
            out.append({'region':head[0], 'perms':head[1], 'path':' '.join(head[5:]) if len(head)>5 else '(anonymous)','size_kb':size,'rss_kb':rss})
    return sorted(out,key=lambda x:x['rss_kb'],reverse=True)[:18]
rows=[]
for seq in range(2):
    for label in (['round54','round55'] if seq==0 else ['round55','round54']):
        cmd=[str(bins[label]),'--tier=vm-only',str(script)]
        start=time.monotonic()
        p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        peak=0; snapshot=[]
        while p.poll() is None:
            rss=mem(p.pid)
            if rss and rss>peak:
                peak=rss
                snapshot=mappings(p.pid)
            time.sleep(0.03)
        out,err=p.communicate()
        elapsed=time.monotonic()-start
        assert p.returncode==0 and '250000' in out,(label,p.returncode,out[-200:],err[-800:])
        item={'group':label,'run':seq,'elapsed_sec':round(elapsed,3),'peak_sample_rss_kb':peak,'peak_vmas':snapshot,'executable_sha256':hashlib.sha256(bins[label].read_bytes()).hexdigest()}
        rows.append(item)
        print(label,seq,item['elapsed_sec'],peak,flush=True)
ans={'workload_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'results':rows,'median_sample_rss_kb':{name:statistics.median(x['peak_sample_rss_kb'] for x in rows if x['group']==name) for name in bins},'method':'Fresh-process 30ms interval /proc/status RSS; smaps large VMA snapshot; non-optimized debug binaries; contended VPS; read-only'}
(e/'memory_map_profile.json').write_text(json.dumps(ans,indent=2))
print('DONE',ans['median_sample_rss_kb'])
