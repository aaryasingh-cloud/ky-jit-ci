"""Filesystem, user, PID, IPC and network-isolated execution for revision 2."""
import pathlib,os,re,tempfile,time,signal,subprocess,hashlib
P=pathlib.Path
BWRAP=P('/mnt/temp/jx-universal-matrix-20261126/tools/bubblewrap/usr/bin/bwrap')
M=P('/mnt/temp')
EXT=M/'jx-external-test-suites-20261126'
BENCH=M/'jx-benchmark-matrix-20261126'
T262=M/'jx-trusted-release-20261125/suite'
NODE=M/'jx-v8-modern-20261126/node-v26.13.1-linux-x64'
def prefix(wd,cmd,timeout):
 wd=P(wd).resolve()
 args=[str(BWRAP),'--unshare-all','--die-with-parent','--new-session','--uid','65534','--gid','65534','--cap-drop','ALL','--proc','/proc','--dev','/dev','--tmpfs','/dev/shm','--tmpfs','/tmp']
 for p in ('/usr','/bin','/sbin','/lib','/lib64','/etc/ld.so.cache','/etc/localtime'):
  if P(p).exists():args+=['--ro-bind',p,p]
 roots=[EXT,BENCH,T262,NODE]
 # Explicit read-only control-suite bind, not the writable ledger parent.
 for ancestor in list(wd.parents)[:3]:
  q=ancestor/'control-suite'
  if q.is_dir():roots.append(q)
 for p in roots:
  if p.exists():args+=['--ro-bind',str(p),str(p)]
 # A pinned native/CLI executable may be outside the public corpus roots.
 # Mount the binary itself, never its entire project or results directory.
 executable=P(str(cmd[0]))
 if executable.is_absolute() and executable.is_file() and not any(executable.is_relative_to(q) for q in roots) and not executable.is_relative_to(P('/usr')):
  if not executable.is_relative_to(M):raise ValueError('unexpected executable location')
  with executable.open('rb') as f:
   if f.read(4)!=b'\x7fELF':raise ValueError('external executable is not ELF')
  args+=['--ro-bind',str(executable),str(executable)]
 args+=['--bind',str(wd),str(wd),'--chdir',str(wd),'--','/usr/bin/prlimit','--core=0','--fsize=2097152','--nofile=128',f'--cpu={int(timeout)+2}','--']
 return args
def proc(cmd,wd,timeout,envextra=None):
 env={'PATH':'/usr/bin:/bin','HOME':str(wd),'TMPDIR':'/tmp','LANG':'C.UTF-8','TZ':'UTC','LC_ALL':'C.UTF-8'}
 env.update(envextra or {})
 t=time.monotonic()
 with tempfile.TemporaryFile() as o,tempfile.TemporaryFile() as e:
  try:
   p=subprocess.Popen(prefix(wd,cmd,timeout)+list(map(str,cmd)),cwd=wd,env=env,stdin=subprocess.DEVNULL,stdout=o,stderr=e,start_new_session=True)
   try:p.wait(timeout=timeout);to=False
   except subprocess.TimeoutExpired:
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    p.wait();to=True
   o.seek(0);e.seek(0);out=o.read(2097152);err=e.read(2097152)
   invalid=False
   try:stdout=out.decode('utf-8');stderr=err.decode('utf-8')
   except UnicodeError:stdout=out.decode('utf-8','replace');stderr=err.decode('utf-8','replace');invalid=True
   infra=p.returncode!=0 and (stderr.startswith('bwrap:') or stderr.startswith('prlimit:'))
   return dict(code=None if infra else p.returncode,timeout=to,ms=round((time.monotonic()-t)*1000,3),stdout=stdout,stderr=stderr,stdout_sha256=hashlib.sha256(out).hexdigest(),stderr_sha256=hashlib.sha256(err).hexdigest(),invalid_utf8=invalid,output_limited=invalid or len(out)>=2097152 or len(err)>=2097152,sandbox='bwrap-readonly-corpora-private-work')
  except (OSError,ValueError) as ex:return dict(code=None,timeout=False,stdout='',stderr=str(ex),output_limited=False,sandbox='unavailable')
def available():
 with tempfile.TemporaryDirectory(dir=M) as d:
  wd=P(d);wd.chmod(0o777)
  x=proc(['/usr/bin/python3','-c','import os,socket; assert os.getuid()==65534; assert not os.path.exists("/root/extraction"); assert not os.path.exists("/mnt/temp/jx-universal-matrix-20261126"); assert os.path.exists("/proc/self"); assert len(os.listdir("/sys"))==0 if os.path.isdir("/sys") else True; open("probe","w").write("ok"); print("sandbox-ok")'],wd,10)
  return x['code']==0 and 'sandbox-ok' in x['stdout'] and (wd/'probe').is_file()
