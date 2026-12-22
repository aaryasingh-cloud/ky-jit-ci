"""Native vendor lanes. These are reference-engine results, never JX credits."""
import argparse,collections,concurrent.futures as cf,hashlib,json,os,pathlib,re,shlex,subprocess,sys,tempfile,time,types
P=pathlib.Path
HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import runner as r
import adapters as a
import sandbox
r.proc=sandbox.proc;r.sandbox_available=sandbox.available
E=a.EXT; B=a.BENCH; S=B/'engine-home/.jsvu/bin'
# Do not permit arbitrary filenames, command injection, log-file options,
# unsafe shell modes, tracing outputs, or flags that hide failed execution.
FLAG=re.compile(r'--[A-Za-z][A-Za-z0-9_-]*(?:=[A-Za-z0-9_.+,-]+)?\Z')
BLOCK=re.compile(r'(?:file|path|directory|output|log|dump|trace|shell|ignore|abort|crash|fuzz|prof|snapshot|cache|predictable|unsafe|sandbox|watchdog|timeout|oom|memory|heap|thread-count)',re.I)
def valid_flags(flags,engine):
    # Explicit, engine-specific capability allowlist, not free-form argv.
    allowed={
      'v8':r'(?:allow-natives-syntax|expose-gc|(?:no-?|no)?(?:turbofan|maglev|turbolev|sparkplug|use-osr|use_osr|incremental-marking|stress-incremental-marking|stress-concurrent-allocation|liftoff|wasm-tier-up|jitless|lazy|opt|always-opt|always-turbofan|concurrent-recompilation)|harmony(?:-[a-z0-9-]+)?|js-[a-z0-9-]+|(?:no-)?stress-(?:opt|scavenge|compaction)|(?:no-)?experimental-wasm-[a-z0-9-]+|(?:no-)?additive-safe-int-feedback|turbolev-additive-safe-int-feedback|superspreading|(?:no-)?wasm-staging)',
      'sm':r'(?:no-ion|no-baseline|no-blinterp|ion-eager|baseline-eager|blinterp-eager|fast-warmup|more-compartments|ion-gvn|ion-warmup-threshold|baseline-warmup-threshold|blinterp-warmup-threshold|no-threads|no-offthread-compile|no-sse[34]|no-native-regexp|no-wasm-baseline|no-wasm-ion|no-wasm-optimizing|wasm-compiler|delazification-mode|setpref)',
      'jsc':r'(?:use[A-Z][A-Za-z0-9]*|forceUnlinkedDFG|jitPolicyScale|thresholdFor[A-Za-z0-9]+)',
    }[engine]
    for f in flags:
      if not FLAG.fullmatch(f):return False
      key=f[2:].split('=')[0]
      if BLOCK.search(key) or not re.fullmatch(allowed,key):return False
    return True
def inside(root,p):
    p=p.resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():raise ValueError('missing or out-of-tree dependency: '+str(p))
    return p
def defer(suite,p,reason,**kw):
    return dict(suite=suite,file=str(p),source_sha256=r.sha(p),status='deferred',reason=reason,**kw)
def plan_v8(p):
    text=p.read_text();root=E/'v8';flags=[x for line in re.findall(r'^\s*//\s+Flags:(.*)$',text,re.M) for x in shlex.split(line)]
    if not valid_flags(flags,'v8'):return defer('v8',p,'unapproved_flag',flags=flags)
    if re.search(r'^\s*//\s*(?:Environment Variables|Resources|META):',text,re.M):return defer('v8',p,'environment_or_resource_contract')
    # Match the upstream TestCase: helper, declared files, actual original.
    deps=[] if re.search(r'^// NO HARNESS$',text,re.M) else [root/'test/mjsunit/mjsunit.js']
    try:
      for line in re.findall(r'//\s+Files:(.*)',text):
        deps.extend(inside(root,root/x) for x in line.split())
    except ValueError as ex:return defer('v8',p,str(ex),flags=flags)
    if p.name=='mjsunit.js' or any(x in p.relative_to(root).parts for x in ('resources','fixtures')):return defer('v8',p,'helper')
    if a.NATIVE.search(text) and '--allow-natives-syntax' not in flags:return defer('v8',p,'native_syntax_not_declared')
    # An explicit quit can bypass the test, and requires vendor skip semantics.
    if re.search(r'\b(?:quit|exit)\s*\(',text):return defer('v8',p,'explicit_exit_requires_vendor_status')
    return dict(suite='v8',file=str(p),source_sha256=r.sha(p),status='ready',flags=flags,dependencies=[str(x) for x in deps],cmd=[str(S/'v8'),*flags,*map(str,deps),str(p)],contract='mjsunit_native')
def sm_module():
    libpath=str(E/'spidermonkey/js/src/tests')
    if libpath not in sys.path:sys.path.insert(0,libpath)
    from lib import jittests
    return jittests
def plan_sm(p):
    j=sm_module();opt=types.SimpleNamespace(valgrind=False,valgrind_all=False,test_reflect_stringify=None,ignore_timeouts=[])
    # Use upstream parser. Unknown directives or permissive crash/OOM policies
    # cannot earn a clean portable verdict.
    import contextlib,io
    msgs=io.StringIO()
    with contextlib.redirect_stdout(msgs):t=j.JitTest.from_file(str(p),opt)
    if msgs.getvalue():return defer('sm',p,'metadata_warning',detail=msgs.getvalue())
    if t.allow_oom or t.allow_unhandlable_oom or t.allow_overrecursed or t.expect_crash or t.valgrind or t.tz_pacific or t.heavy or t.slow:
      return defer('sm',p,'special_variant_or_resource_policy')
    if not valid_flags(t.jitflags,'sm'):return defer('sm',p,'unapproved_flag',flags=t.jitflags)
    # Validate include locations before calling upstream command builder.
    try:
      deps=[inside(P(j.LIB_DIR),P(j.LIB_DIR)/x) for x in t.other_lib_includes]+[inside(E/'spidermonkey',p.parent/x) for x in t.other_script_includes]
    except ValueError as ex:return defer('sm',p,str(ex))
    prologue=P(j.LIB_DIR)/'prologue.js'
    if (1+len(t.test_also))*2**len(t.test_join)>64:return defer('sm',p,'variant_budget_requires_separate_campaign')
    variants=[]
    for variant in t.copy_variants([[]]):
      if not valid_flags(variant.jitflags,'sm'):return defer('sm',p,'unapproved_variant_flag',flags=variant.jitflags)
      cmd=variant.command([str(S/'sm'),'-p',str(prologue)],j.LIB_DIR,j.MODULE_DIR,'@WORK@')
      variants.append(dict(cmd=cmd,flags=variant.jitflags,skip_condition=variant.skip_if_cond))
    return dict(suite='sm',file=str(p),source_sha256=r.sha(p),status='ready',flags=t.jitflags,dependencies=[str(prologue),*map(str,deps)],variants=variants,contract='spidermonkey_upstream',expected_error=t.expect_error,expected_exit=t.expect_status,skip_condition=t.skip_if_cond,module=t.is_module)
def plan_jsc(p):
    text=p.read_text();flags=[];directives=re.findall(r'^\s*//@\s*(.*?)\s*$',text,re.M)
    for d in directives:
      if d in ('runDefault','runDefault()'):continue
      m=re.fullmatch(r'(?:runDefault|requireOptions)\((.*)\)',d)
      if not m:return defer('jsc',p,'complex_ruby_directive',directive=d)
      args=m[1]
      if not re.fullmatch(r'"[^"\\]*"(?:\s*,\s*"[^"\\]*")*',args):return defer('jsc',p,'complex_option_expression')
      flags.extend(re.findall(r'"([^"]*)"',args))
    if not valid_flags(flags,'jsc'):return defer('jsc',p,'unapproved_flag',flags=flags)
    # testLoopCount and noInline are genuine globals in the installed JSC shell.
    if re.search(r'\b(?:quit|exit)\s*\(',text):return defer('jsc',p,'explicit_exit_requires_driver')
    if p.name in ('shell.js','browser.js') or 'resources' in p.parts:return defer('jsc',p,'helper')
    return dict(suite='jsc',file=str(p),source_sha256=r.sha(p),status='ready',flags=flags,dependencies=[],cmd=[str(S/'jsc'),*flags,str(p)],contract='jsc_single_explicit_variant')
def plan_hermes(p):
    text=p.read_text();runs=re.findall(r'^\s*//\s*RUN:\s*(.*?)\s*$',text,re.M)
    choices=[]
    for line in runs:
      if line.count('|')!=1 or any(x in line for x in (';','\\','<','>','not ')):continue
      left,right=line.split('|');rf=shlex.split(right)
      if not rf or rf[0]!='%FileCheck' or rf[-1]!='%s':continue
      rf=rf[1:-1]
      if not all(x in ('--match-full-lines','--strict-whitespace','--allow-empty') or re.fullmatch(r'--check-prefix(?:es)?=[A-Z0-9_,]+',x) for x in rf):continue
      check=['/usr/bin/FileCheck-18',*rf,str(p),'--input-file=@OUTPUT@']
      parts=left.split('&&')
      if len(parts)==1:
        lf=shlex.split(parts[0])
        if not lf or lf[0]!='%hermes' or lf[-1]!='%s':continue
        if not all(x in ('-O','-O0','-target=HBC','-exec','-lazy','-strict','-non-strict') for x in lf[1:-1]):continue
        choices.append(dict(cmd=[str(S/'hermes'),*lf[1:-1],str(p)],check=check,run=line))
      elif len(parts)==2:
        compile_args=shlex.split(parts[0]);execute_args=shlex.split(parts[1])
        if not compile_args or compile_args[0]!='%hermes' or compile_args[-1]!='%s' or execute_args!=['%hermes','%t.hbc']:continue
        opts=compile_args[1:-1]
        if '-emit-binary' not in opts or '-out' not in opts:continue
        i=opts.index('-out')
        if i+1>=len(opts) or opts[i+1]!='%t.hbc':continue
        if not all(x in ('-O','-O0','-target=HBC','-emit-binary','-out','%t.hbc','-strict','-non-strict') for x in opts):continue
        bc='@WORK@/variant-'+str(len(choices))+'.hbc'
        choices.append(dict(compile=[str(S/'hermes'),*[bc if x=='%t.hbc' else x for x in opts],str(p)],cmd=[str(S/'hermes'),bc],check=check,run=line))
    if not choices:return defer('hermes',p,'non_direct_lit_pipeline')
    return dict(suite='hermes',file=str(p),source_sha256=r.sha(p),status='ready',variants=choices,declared_variants=len(runs),dependencies=[],contract='real_llvm_filecheck')
def plan_qjs(p):
    flags={'test_closure.js':[],'test_language.js':[],'test_builtin.js':['--std'],'test_loop.js':[],'test_bigint.js':[],'test_intl.js':['--experimental'],'test_cyclic_import.js':[],'test_worker.js':[],'test_std.js':[],'test_rw_handler.js':[]}
    if p.name not in flags:return defer('quickjs',p,'nonselected_make_target_or_fixture')
    return dict(suite='quickjs',file=str(p),source_sha256=r.sha(p),status='ready',flags=flags[p.name],dependencies=[str(x) for x in sorted(p.parent.glob('*.js')) if x.is_file() and x!=p],cmd=[str(B/'tools/quickjs-original/qjs'),*flags[p.name],'tests/'+p.name],contract='upstream_make_test_command')
PLANS={'v8':(E/'v8/test/mjsunit',plan_v8),'sm':(E/'spidermonkey/js/src/jit-test/tests',plan_sm),'jsc':(E/'javascriptcore/JSTests/stress',plan_jsc),'hermes':(E/'hermes-main/test/hermes',plan_hermes),'static-hermes':(E/'hermes/test/hermes',plan_hermes),'quickjs':(E/'quickjs/tests',plan_qjs)}
def run_one(case,work,timeout):
    p=P(case['file']);assert r.sha(p)==case['source_sha256']
    dependencies={x:r.sha(P(x)) for x in case['dependencies']}
    if 'dependency_sha256' in case:assert dependencies==case['dependency_sha256']
    with tempfile.TemporaryDirectory(dir=work) as temp:
      wd=P(temp);wd.chmod(0o777);results=[]
      if case['contract']=='upstream_make_test_command':
        # Preserve Makefile's relative path and original file layout, without
        # granting the test write access to the downloaded checkout.
        import shutil
        shutil.copytree(p.parent,wd/'tests')
        for f in (wd/'tests').rglob('*'):
          if f.is_dir():f.chmod(0o777)
          elif f.is_file():f.chmod(0o644)

      variants=case.get('variants',[{'cmd':case.get('cmd')}])
      for v in variants:
        cmd=[x.replace('@WORK@',str(wd)) for x in v['cmd']]
        compiled=None
        if 'compile' in v:
          cc=[x.replace('@WORK@',str(wd)) for x in v['compile']]
          compiled=r.proc(cc,wd,timeout)
          if not r.clean(compiled):
            results.append(dict(status='unverified',reason='vendor_bytecode_compile_failed',argv=cc,process=compiled));continue
        q=r.proc(cmd,wd,timeout)
        status='native_observed_pass' if r.clean(q) else 'native_failed_or_unsupported'
        reason='vendor_exit_status_only'
        if q['timeout'] or q['output_limited'] or q['code'] is None or q['code']<0:status='unverified';reason=r.fail_reason(q)
        if re.search(r'(?:unknown|unrecognized|invalid|unsupported) (?:command line )?(?:option|flag)|ignoring (?:unknown )?(?:option|flag)',q['stderr'],re.I):
          status='unverified';reason='engine_flag_rejected'
        if case['contract']=='spidermonkey_upstream' and status!='unverified':
          j=sm_module();opt=types.SimpleNamespace(valgrind=False,valgrind_all=False,test_reflect_stringify=None,ignore_timeouts=[])
          t=j.JitTest.from_file(str(p),opt)
          t.skip_if_cond=v.get('skip_condition',t.skip_if_cond)
          u=j.check_output(q['stdout'],q['stderr'],q['code'],q['timeout'],t,opt)
          status={'OK':'native_observed_pass','SKIPPED':'native_skipped','FAILED':'native_failed_or_unsupported'}[u.name];reason='upstream_check_output'
        if 'check' in v and status=='native_observed_pass':
          f=wd/'actual.txt';f.write_text(q['stdout']);f.chmod(0o644)
          chk=r.proc([('--input-file='+str(f)) if x=='--input-file=@OUTPUT@' else x for x in v['check']],wd,timeout)
          status='native_observed_pass' if r.clean(chk) else 'native_failed_or_unsupported';reason='real_filecheck';q['filecheck']=chk
        results.append(dict(status=status,reason=reason,argv=cmd,process=q,compile_process=compiled))
      assert r.sha(p)==case['source_sha256'] and all(r.sha(P(x))==h for x,h in dependencies.items())
      return case|dict(status='executed',dependency_sha256=dependencies,results=results,jx=dict(status='unverified',reason='vendor_native_lane_not_jx_execution'),all_declared_variants_executed=len(variants)==case.get('declared_variants',len(variants)) and case['contract'] not in ('jsc_single_explicit_variant',))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=P,required=True);ap.add_argument('--suite',action='append',choices=PLANS);ap.add_argument('--limit-per-suite',type=int,default=0);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--timeout',type=float,default=15);arg=ap.parse_args()
    assert 1<=arg.workers<=6 and r.sandbox_available()
    arg.out.mkdir(parents=True,exist_ok=False);work=arg.out/'work';work.mkdir()
    selected=[];inv=collections.defaultdict(collections.Counter);n=collections.Counter()
    # Native flags are recorded exactly; helpers never execute as root.
    with (arg.out/'manifest.jsonl').open('x') as f:
      for name,(root,planner) in PLANS.items():
        if arg.suite and name not in arg.suite:continue
        for p in sorted(set(root.rglob('*.js')) | (set(root.rglob('*.mjs')) if name=='v8' else set())):
          if not p.is_file() or p.is_symlink():continue
          try:c=planner(p)
          except (ValueError,UnicodeError,AssertionError,AttributeError) as e:c=defer(name,p,'metadata_error',detail=str(e))
          c['suite']=name;inv[name][c['status']]+=1
          if c['status']=='ready':c['dependency_sha256']={x:r.sha(P(x)) for x in c['dependencies']}
          if c['status']=='ready' and (not arg.limit_per_suite or n[name]<arg.limit_per_suite):selected.append(c);n[name]+=1;c=c|dict(selected=True)
          else:c=c|dict(selected=False)
          f.write(json.dumps(c)+'\n')
    counts=collections.defaultdict(collections.Counter);completed=0;seen=set()
    expected={(c['suite'],c['file']) for c in selected};assert len(expected)==len(selected)
    pins={str(p):r.sha(p) for p in (HERE/'vendor.py',HERE/'sandbox.py',sandbox.BWRAP,HERE.parent/'runner.py',S/'v8',S/'sm',S/'jsc',S/'hermes',B/'tools/quickjs-original/qjs',P('/usr/bin/FileCheck-18'))}
    for p in (B/'engine-home/.jsvu/engines').rglob('*'):
      if p.is_file() and not p.is_symlink():pins[str(p)]=r.sha(p)
    (arg.out/'pins.json').write_text(json.dumps(pins,indent=2))
    def report(done=False):
      x=dict(expected=len(selected),completed=completed,complete=done,inventory={k:dict(v) for k,v in inv.items()},selected=dict(n),results={k:dict(v) for k,v in counts.items()},jx_pass_credit=0)
      p=arg.out/'summary.tmp';p.write_text(json.dumps(x,indent=2));p.replace(arg.out/'summary.json')
      print('native vendor',completed,'/',len(selected),flush=True)
    report()
    with (arg.out/'results.jsonl').open('x',buffering=1) as f,cf.ThreadPoolExecutor(max_workers=arg.workers) as pool:
      # bounded active futures
      it=iter(selected);active=set()
      def submit():
        c=next(it,None)
        if c:active.add(pool.submit(run_one,c,work,arg.timeout))
      for _ in range(arg.workers):submit()
      last=time.monotonic()
      while active:
        done,_=cf.wait(active,timeout=5,return_when=cf.FIRST_COMPLETED)
        for fut in done:
          active.remove(fut);c=fut.result();key=c['suite'],c['file'];assert key in expected and key not in seen;seen.add(key);f.write(json.dumps(c)+'\n');completed+=1
          for x in c['results']:counts[c['suite']][x['status']]+=1
          submit()
        if time.monotonic()-last>5:report();last=time.monotonic()
      f.flush();os.fsync(f.fileno())
    assert seen==expected and all(r.sha(P(p))==h for p,h in pins.items())
    report(True)
if __name__=='__main__':main()
