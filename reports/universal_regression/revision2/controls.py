"""Adversarial supervisor and isolation checks. No upstream files are modified."""
import pathlib,tempfile,json,sys,os
import sandbox,vendor,phase_matrix
P=pathlib.Path
def main():
 rows=[]
 def check(name,condition):
  assert condition,name;rows.append(name);print('PASS',name,flush=True)
 check('bubblewrap_admission',sandbox.available())
 check('v8_real_flags',vendor.valid_flags(['--allow-natives-syntax','--expose-gc','--turbofan'],'v8'))
 check('flag_injection_rejected',not vendor.valid_flags(['--allow-natives-syntax;id'],'v8'))
 check('file_option_rejected',not vendor.valid_flags(['--logfile=/tmp/a'],'v8'))
 check('unapproved_flag_rejected',not vendor.valid_flags(['--unknown-option'],'v8'))
 check('shell_option_rejected',not vendor.valid_flags(['--shell'],'v8'))
 try:vendor.inside(vendor.E/'v8',P('/etc/passwd'));inside=False
 except ValueError:inside=True
 check('dependency_path_escape_rejected',inside)
 with tempfile.TemporaryDirectory(dir='/mnt/temp') as d:
  root=P(d);work=root/'work';work.mkdir();work.chmod(0o777)
  outside=root/'private.txt';outside.write_text('private')
  q=sandbox.proc(['/usr/bin/python3','-c','import os; print(os.path.exists('+repr(str(outside))+'));print(os.getuid());print(os.path.exists("/root/extraction"))'],work,5)
  check('sibling_and_live_source_hidden',q['code']==0 and q['stdout'].splitlines()==['False','65534','False'])
  src=vendor.E/'v8/test/mjsunit/mjsunit.js'
  code='import os,sys\ntry:\n fd=os.open('+repr(str(src))+',os.O_WRONLY|os.O_APPEND);os.close(fd);sys.exit(1)\nexcept OSError:print("readonly")'
  q=sandbox.proc(['/usr/bin/python3','-c',code],work,5)
  check('upstream_files_readonly',q['code']==0 and q['stdout'].strip()=='readonly')
  q=sandbox.proc(['/usr/bin/python3','-c','import os;os.write(1,bytes([255]))'],work,5)
  check('invalid_utf8_not_lossy_pass',q['invalid_utf8'] and q['output_limited'])
  q=sandbox.proc(['/usr/bin/python3','-c','import time;time.sleep(10)'],work,1)
  check('wall_timeout_enforced',q['timeout'])
  q=sandbox.proc(['/usr/bin/python3','-c','import os;os.write(1,b"x"*3000000)'],work,5)
  check('output_limit_enforced',q['output_limited'] or q['code']!=0)
  q=sandbox.proc(['/usr/bin/python3','-c','import sys;sys.exit(7)'],work,5)
  check('nonzero_exit_not_success',q['code']==7)
  q=sandbox.proc(['/usr/bin/python3','-c','import os;print(open("/proc/net/route").read().strip().count("\\n"))'],work,5)
  check('private_network_no_routes',q['code']==0 and q['stdout'].strip()=='0')
  q=sandbox.proc(['/usr/bin/FileCheck-18','--version'],work,5)
  check('real_filecheck_available',q['code']==0 and 'LLVM' in q['stdout'])
  expected=work/'check.txt';expected.write_text('// CHECK: value=42\n// CHECK-NEXT: end\n')
  actual=work/'actual.txt';actual.write_text('value=41\nend\n')
  q=sandbox.proc(['/usr/bin/FileCheck-18','--match-full-lines',expected,'--input-file='+str(actual)],work,5)
  check('filecheck_rejects_wrong_value',q['code']!=0)
 print(json.dumps(dict(passed=len(rows),checks=rows)),flush=True)
if __name__=='__main__':main()
