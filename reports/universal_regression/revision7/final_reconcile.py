"""Full same-goal reconciliation, preserving vendor dialect separately."""
import parser_audit as a
import json,pathlib,collections,hashlib,argparse
P=pathlib.Path
D=a.D
def snap(p):
 if not p.exists():return [],None
 raw=p.read_bytes();raw=raw[:raw.rfind(b'\n')+1]
 return [json.loads(l) for l in raw.splitlines()],hashlib.sha256(raw).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);args=ap.parse_args();args.out.mkdir()
 plan=a.read(a.SOURCE/'manifest.jsonl');assert len(plan)==29600
 ref,refhash=snap(D/'v7-parser-oracle/references.jsonl');assert len(ref)==len(plan)
 refs={(x['suite'],x['file']):x for x in ref};assert len(refs)==len(plan)
 native,nh=snap(D/'v7-native-grammar/results.jsonl');natives={(x['suite'],x['file']):x for x in native};assert len(natives)==len(native)
 jx={};hashes={};dups=0
 for lane in ('v6-all-corpus/parse-results.jsonl','v7-supplemental/results.jsonl'):
  rows,h=snap(D/lane);hashes[lane]=h
  for x in rows:
   k=x['suite'],x['file']
   if k in jx:
    old=jx[k]
    assert old['source_sha256']==x['source_sha256'] and old['goal']==x['goal'] and old['status']==x['status'],k
    dups+=1
   jx[k]=x
 counts=collections.Counter();suites=collections.defaultdict(collections.Counter);issues=[];groups=collections.Counter()
 with (args.out/'ledger.jsonl').open('x') as f:
  for c in plan:
   k=c['suite'],c['file'];v=refs[k];j=jx.get(k);n=natives.get(k)
   assert v['source_sha256']==c['source_sha256'] and v['goal']==c['parse_goal']
   assert not n or n['source_sha256']==v['source_sha256']
   expected=v['reference'];actual=j['status'] if j else 'pending'
   assert not j or j['source_sha256']==v['source_sha256'] and j['goal']==v['goal']
   vendor=expected=='rejected' and n is not None and n['status']=='native_grammar_accepted'
   if expected=='accepted':
    klass={'parser_accepted':'valid_accepted','parser_rejected':'valid_rejected','inconclusive':'valid_inconclusive','pending':'valid_pending'}[actual]
   elif vendor:
    klass='vendor_only_'+actual
   elif expected=='rejected':
    klass='standard_rejected_'+actual
   else:klass='reference_'+expected+'_'+actual
   counts[klass]+=1;suites[c['suite']][klass]+=1
   out=dict(suite=k[0],file=k[1],source_sha256=c['source_sha256'],goal=c['parse_goal'],classification=klass,expected=expected,actual=actual,native_grammar=n['status'] if n else None)
   f.write(json.dumps(out)+'\n')
   if klass=='valid_rejected' or klass=='standard_rejected_parser_accepted':
    diag=(j.get('evidence') or {}).get('diagnostic') or 'accepted invalid under standard parser consensus'
    group=diag.split(': ',1)[-1];groups[group]+=1
    issues.append(out|dict(path=c['path'],diagnostic=diag,oracle=v['oracles'],vendor_flags=c['vendor_flags'],original_reason=c['original_reason']))
 assert sum(counts.values())==len(plan)
 report=dict(indexed=len(plan),unique_jx_observations=len(jx),duplicate_observations_agreed=dups,reference_complete=True,complete=len(jx)==len(plan),counts=dict(counts),suites={k:dict(v) for k,v in suites.items()},issue_groups=dict(groups),source_hashes=hashes,reference_hash=refhash,native_hash=nh,scope='Pinned release grammar evidence only; standard parser consensus is not runtime compatibility or proof of spec correctness.')
 (args.out/'summary.json').write_text(json.dumps(report,indent=2));(args.out/'actionable-disagreements.json').write_text(json.dumps(issues,indent=2))
 print(json.dumps({k:v for k,v in report.items() if k not in ('issue_groups','source_hashes')},indent=2))
if __name__=='__main__':main()
