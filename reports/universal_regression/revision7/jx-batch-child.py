"""Inside private sandbox: isolated parser-only child per original file."""
import json,sys,pathlib,subprocess,tempfile,os
P=pathlib.Path
binary=sys.argv[1]
for c in json.loads(P(sys.argv[2]).read_text()):
 with tempfile.TemporaryDirectory(dir=os.getcwd()) as d:
  e=P(d)/'evidence.json';cmd=[binary,'--source',c['path'],'--evidence',str(e),'--parse-only']
  if c['goal']=='module':cmd+=['--module']
  status='inconclusive';ev=None;diag=None
  try:
   q=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=8)
   if q.returncode==0 and e.is_file():
    ev=json.loads(e.read_text())
    if ev.get('protocol')==1 and ev.get('audit_revision')==2 and ev.get('tier')=='reference_interpreter' and ev.get('phase')=='parse':
     if ev.get('outcome')=='success' and ev.get('parse_completed') is True:status='parser_accepted'
     elif ev.get('outcome')=='error' and ev.get('parse_completed') is False:status='parser_rejected'
   else:diag=q.stderr.decode('utf-8','replace')[:1000]
  except (OSError,ValueError,subprocess.TimeoutExpired) as ex:diag=str(ex)
  print(json.dumps(dict(id=c['id'],status=status,evidence=ev,diagnostic=diag)),flush=True)
