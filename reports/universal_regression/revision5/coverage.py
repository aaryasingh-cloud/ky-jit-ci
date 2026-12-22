"""Coverage inventory across frozen releases; never a merged compatibility score."""
import pathlib,json,collections,hashlib,argparse
P=pathlib.Path
D=P('/mnt/temp/jx-universal-matrix-20261126')
def read(p):
 raw=p.read_bytes();raw=raw[:raw.rfind(b'\n')+1]
 return [json.loads(x) for x in raw.splitlines()],dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def index(rows):
 out={}
 for r in rows:
  k=(r['suite'],r['file']);assert k not in out,k;out[k]=r
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);arg=ap.parse_args()
 arg.out.mkdir(parents=True,exist_ok=False)
 rows,meta=read(D/'baseline-full/manifest.jsonl');base=index(rows);assert len(base)==29600
 eligible={k for k,c in base.items() if c['status']=='eligible'}
 executed=set();lanes={};sources=[meta];per=collections.defaultdict(collections.Counter)
 for name in ('baseline-full','v3-webkit-recheck','v2-portable-dependencies','v5-sm-report','v5-hermes-filecheck'):
  p=D/name
  if not (p/'manifest.jsonl').exists():continue
  m,meta=read(p/'manifest.jsonl');sources.append(meta)
  # dependency lane uses different suite labels. Resolve exact source path.
  bypath={str(P(c['path']).resolve()):k for k,c in base.items()}
  mapped={}
  for c in m:
   k=bypath[str(P(c['path']).resolve())];assert c['source_sha256']==base[k]['source_sha256']
   mapped[(c['suite'],c['file'])]=k
   if name=='baseline-full':
    if c['status']=='eligible':eligible.add(k)
   else:eligible.add(k)
  if not (p/'results.jsonl').exists():continue
  rr,meta=read(p/'results.jsonl');sources.append(meta);counts=collections.Counter()
  for k,x in index(rr).items():
   j=mapped[k];assert base[j]['source_sha256']==x['source_sha256']
   executed.add(j);counts[x['jx_reference']['status']]+=1
  pins=json.loads((p/'pins.json').read_text()) if (p/'pins.json').exists() else {}
  lanes[name]=dict(executed=len(rr),counts=dict(counts),binary_pins={k:v for k,v in pins.items() if k.endswith('/jx') or k.endswith('/jx-test262')})
 for k in base:
  per[k[0]]['indexed']+=1
  if k in eligible:per[k[0]]['eligible']+=1
  if k in executed:per[k[0]]['executed']+=1
  elif k in eligible:per[k[0]]['pending']+=1
  else:per[k[0]]['deferred']+=1
 assert executed<=eligible
 s=dict(indexed=len(base),eligible=len(eligible),unique_executed=len(executed),pending=len(eligible-executed),deferred=len(base)-len(eligible),suites={k:dict(v) for k,v in per.items()},lanes=lanes,source_prefixes=sources,scope='Coverage only. Different frozen binaries and contracts; no combined pass rate.')
 (arg.out/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
 print(json.dumps({k:v for k,v in s.items() if k!='source_prefixes'},indent=2))
if __name__=='__main__':main()
