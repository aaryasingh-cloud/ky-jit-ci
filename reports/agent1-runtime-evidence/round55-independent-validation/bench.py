#!/usr/bin/env python3
import hashlib,json,pathlib,subprocess,time,statistics,datetime
root=pathlib.Path('/root/extraction/dataset/data/ky-jit/ir')
e=root/'reports/agent1-runtime-evidence/round55-independent-validation'
old=root/'reports/agent1-runtime-evidence/round54-physical-ordinary/pinned-round54-vm-cli'
new=root/'reports/agent1-runtime-evidence/round55-physical-vm-ordinary/pinned-round55-vm-cli'
script=e/'identity500k.js'
rows=[]
for j in range(4):
 for group,binary in [('round54',old),('round55',new)] if j%2==0 else [('round55',new),('round54',old)]:
  stamp=time.monotonic()
  p=subprocess.run(['/usr/bin/time','-f','TIME_REAL_SEC=%e RSS_KB=%M',str(binary),'--tier=vm-only',str(script)],capture_output=True,text=True,timeout=180)
  real=time.monotonic()-stamp
  part=p.stderr.splitlines()
  fields=[x for x in part if x.startswith('TIME_REAL_SEC=')]
  if not fields or p.returncode or not ('250000' in p.stdout):
   raise RuntimeError(f'{group} run={j} code={p.returncode} stdout={p.stdout[-400:]} stderr={p.stderr[-700:]}')
  x=fields[-1].split()
  rows.append(dict(group=group,rep=j,wall_os_sec=float(x[0].split('=')[1]),max_rss_kb=int(x[1].split('=')[1]),elapsed_sec=round(real,4),stdout=p.stdout.strip()[-200:]))
  print(group,j,rows[-1]['wall_os_sec'],rows[-1]['max_rss_kb'],flush=True)
result=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),method='new independent ordinary identity 500k test; four alternating cold process repetitions; shared VPS; debug binaries; NOT matching Round54 original input',sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [old,new,script]},samples=rows,summary={g:{m:statistics.median(r[m] for r in rows if r['group']==g) for m in ['wall_os_sec','max_rss_kb']} for g in ['round54','round55']})
result['ratio_round55_over_round54']=result['summary']['round55']['wall_os_sec']/result['summary']['round54']['wall_os_sec']
(e/'perf.json').write_text(json.dumps(result,indent=2)+'\n')
print('SUMMARY',json.dumps(result['summary']), 'RATIO',result['ratio_round55_over_round54'])
