import pathlib,subprocess,hashlib,statistics,json,re
e=pathlib.Path(__file__).resolve().parent
root=e.parent
bins={'round54':root/'round54-physical-ordinary'/'pinned-round54-vm-cli',
      'round55':root/'round55-physical-vm-ordinary'/'pinned-round55-vm-cli',
      'round56_reconciled':pathlib.Path('/mnt/sharedata/cargo-target/agent2-round56/reconciled/jx-production-pinned')}
source=root/'round55-independent-validation'/'identity500k.js'
rows=[]
for trial in range(3):
 groups=list(bins)
 groups=groups[trial:]+groups[:trial]
 for g in groups:
  r=subprocess.run(['/usr/bin/time','-f','WALL_SEC=%e RSS_KB=%M',str(bins[g]),'--tier=vm-only',str(source)],capture_output=True,text=True,timeout=180)
  assert r.returncode==0 and r.stdout.strip().splitlines()[-1]=='250000',(g,r.returncode,r.stdout[-500:],r.stderr[-500:])
  assert 'JX-TIER-ENTER: vm' in r.stderr and 'JX-TIER: vm' in r.stderr and 'JX-TIER: interpreter' not in r.stderr,(g,r.stderr)
  wall=float(re.search(r'WALL_SEC=([0-9.]+)',r.stderr)[1]);rss=int(re.search(r'RSS_KB=(\d+)',r.stderr)[1])
  rows.append(dict(group=g,trial=trial,wall_sec=wall,rss_kb=rss,stdout=r.stdout.strip(),stderr=r.stderr.strip()))
  print(g,trial,wall,rss,flush=True)
result={'scope':'Original Round55 JS 500k allocation workload, pinned Cargo dev opt-level=1 binaries, three rotated cold runs on shared VPS; Round56 is Agent2 reconciled production pin, not newer Agent3 revision',
        'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'binary_sha256':{g:hashlib.sha256(p.read_bytes()).hexdigest() for g,p in bins.items()},
        'samples':rows,
        'summary':{g:{m:statistics.median(x[m] for x in rows if x['group']==g) for m in ('wall_sec','rss_kb')} for g in bins}}
(e/'original-vm-performance.json').write_text(json.dumps(result,indent=2)+'\n')
print('SUMMARY',json.dumps(result['summary']),flush=True)
