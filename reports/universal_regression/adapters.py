"""Conservative suite admission: never silently strip flags or fake host hooks."""
import pathlib,re,json,hashlib
P=pathlib.Path
EXT=P('/mnt/temp/jx-external-test-suites-20261126')
T262=P('/mnt/temp/jx-trusted-release-20261125/suite')
BENCH=P('/mnt/temp/jx-benchmark-matrix-20261126')
SPECS={
 'test262':(T262/'test','test262'),
 'v8-mjsunit':(EXT/'v8/test/mjsunit','mjsunit'),
 'v8-webkit':(EXT/'v8/test/webkit','webkit'),
 'sm-jit':(EXT/'spidermonkey/js/src/jit-test/tests','sm'),
 'sm-jstests':(EXT/'spidermonkey/js/src/tests/non262','sm'),
 'sm-test262':(EXT/'spidermonkey/js/src/tests/test262','vendor-test262'),
 'jsc-stress':(EXT/'javascriptcore/JSTests/stress','jsc'),
 'quickjs':(EXT/'quickjs/tests','quickjs'),
 'hermes':(EXT/'hermes-main/test/hermes','hermes'),
 'static-hermes':(EXT/'hermes/test/hermes','hermes'),
 'hermes-compiler':(EXT/'hermes-main/test','compiler'),
 'static-hermes-compiler':(EXT/'hermes/test','compiler'),
 'core-js':(EXT/'core-js/tests','library'),
 'babel':(EXT/'babel/packages','library'),
 'typescript':(EXT/'typescript/tests/cases','compiler'),
 'lodash':(EXT/'lodash/test','library'),
 'rxjs':(EXT/'rxjs/packages','library'),
 'acorn':(EXT/'acorn/test','library'),
 'esprima':(EXT/'esprima/test','library'),
 'wpt':(EXT/'wpt','web'),
 'node':(EXT/'node/test','runtime'),
 'bun':(EXT/'bun/test','runtime'),
 'deno':(EXT/'deno/tests','runtime'),
 'jetstream2':(BENCH/'suites/jetstream2','benchmark'),
 'jetstream3':(BENCH/'suites/jetstream3','benchmark'),
 'octane':(BENCH/'suites/octane','benchmark'),
 'kraken':(BENCH/'suites/kraken','benchmark'),
 'sunspider':(BENCH/'suites/webkit-legacy/PerformanceTests/SunSpider','benchmark'),
 'ares6':(BENCH/'suites/webkit-legacy/PerformanceTests/ARES-6','benchmark'),
}
DEFER={'vendor-test262':'use pinned official Test262 manifest; vendor copy not independent',
 'compiler':'compiler diagnostics or build harness required',
 'library':'upstream package build and test runner required',
 'web':'browser WPT testharness/host required',
 'runtime':'runtime-specific host and test runner required',
 'benchmark':'official workload driver and correctness/score contract required'}
HOST=re.compile(r'\b(?:load|loadRelativeToScript|read|readFile|readbuffer|evaluate|evalcx|newGlobal|createRealm|Realm|d8|WScript|quit|exit|gc|gczeal|gcparam|oomTest|assertEqArray|assertDeepEq|reportCompare|reportMatch|printBugNumber|printStatus|inSection|noInline|neverInline|noDFG|noFTL|optimizeNextInvocation|testLoopCount|$vm|HermesInternal|hermesInternal|require|setTimeout|setInterval|queueMicrotask|drainJobQueue|drainMicrotasks|Worker|importScripts|document|window|navigator|process|console|WebAssembly|Atomics|SharedArrayBuffer)\s*(?:\(|\.|\[|\b)')
ASYNC=re.compile(r'\b(?:async|await|Promise|then|catch|finally|setTimeout|setInterval)\s*(?:\(|\b)|\.then\b')
# catch/finally are ordinary language constructs; do not reject synchronous try/catch.
ASYNC=re.compile(r'\b(?:async|await|Promise|queueMicrotask|setTimeout|setInterval)\b|\.then\b|\$DONE\b')
NATIVE=re.compile(r'(?<![\w$])%[A-Za-z_]\w*\s*\(')
DIRECTIVE=re.compile(r'^\s*(?:(?://[^\n]*\n|/\*[\s\S]*?\*/)\s*)*["\']use strict["\']\s*;?')
ASSERT=re.compile(r'\b(?:assert\w*|shouldBe\w*|shouldThrow\w*|testPassed|testFailed)\s*\(')
THROW=re.compile(r'\bthrow\b')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def case(suite,p,root,kind):
 rel=p.relative_to(root).as_posix()
 r=dict(suite=suite,file=rel,path=str(p),kind=kind,source_sha256=digest(p),status='deferred')
 def no(reason):return r|dict(reason=reason)
 if kind in DEFER:return no(DEFER[kind])
 if p.name in ('shell.js','browser.js','mjsunit.js','assert.js','standalone-pre.js','standalone-post.js') or any(x in rel.split('/') for x in ('resources','fixtures','fixture','lib','harness')) or '_FIXTURE' in rel:return no('helper_or_fixture')
 try:t=p.read_text()
 except UnicodeError:return no('non_utf8_source')
 if len(t)>512000:return no('large_case_needs_explicit_budget')
 if re.search(r'\b(?:import|export)\s*(?:[({*\w]|["\'])',t):return no('module_or_dynamic_import_contract')
 if ASYNC.search(t):return no('async_requires_native_completion_contract')
 if NATIVE.search(t):return no('engine_intrinsic')
 if re.search(r'^\s*//\s*(?:Flags|Files|Resources|Environment Variables|META):\s*\S|\|jit-test\||\|reftest\||//@\s*(?:requireOptions|skip|run|require)',t,re.M):return no('suite_metadata_requires_specialized_runner')
 # The QuickJS upstream explicitly treats this absent helper as optional.
 # Do not remove it from executed source; only recognize its documented fallback.
 scan=t
 if kind=='quickjs' and not (root/'test_assert.js').exists():
  scan=scan.replace('// load more elaborate version of assert if available','').replace('try { __loadScript("test_assert.js"); } catch(e) {}','')
 if kind=='sm':
  # An optional constant-success reporting footer is not the assertion body.
  scan=re.sub(r'if\s*\(typeof reportCompare\s*===?\s*["\']function["\']\s*\)\s*reportCompare\(0,\s*0\);?', '',scan)
 if HOST.search(scan):return no('host_specific_or_dependency')
 if re.search(r'\b(?:Date\.now|Math\.random|performance\.now|Intl\.|Temporal\.Now)\s*\(',t):return no('nondeterministic_or_environment_sensitive')
 headers=[];posts=[];expected=None;checks=[]
 if kind=='mjsunit':
  if not ASSERT.search(t):return no('no_assertion_contract')
  headers=[str(root/'mjsunit.js')]
 elif kind=='sm':
  if not re.search(r'\bassertEq\s*\(',t):return no('only_assertEq_portable_subset')
  if re.search(r'\b(?:assert(?!(?:Eq|ThrowsInstanceOf)\b)\w*|reportCompare|options|version|setJitCompilerOption|inIon|inJit|bailout|enableGeckoProfiling|disassemble|wasm\w*)\s*\(',scan):return no('additional_shell_contract')
  headers=['@assertEq']
 elif kind=='webkit':
  exp=p.with_name(p.stem+'-expected.txt')
  if not exp.is_file():return no('missing_expected_output')
  headers=[str(root/'resources/standalone-pre.js')]
  posts=[str(root/'resources/standalone-post.js')]
  expected=str(exp)
 elif kind=='hermes':
  # Only literal FileCheck expectations, not compiler IR or regex substitutions.
  runs=re.findall(r'^\s*//\s*RUN:\s*(.*)$',t,re.M)
  if not runs or not any('%hermes' in x and '%FileCheck --match-full-lines %s' in x and not any(y in x for y in ('-dump','not ','%hermesc','--check-prefix','-emit-binary','-target=HBC -O0')) for x in runs):return no('nonportable_lit_contract')
  if re.search(r'//\s*CHECK-(?!NEXT:)[A-Z-]+:',t):return no('unsupported_filecheck_directive')
  checks=[(m.group(1) or '',m.group(2).strip()) for m in re.finditer(r'^\s*//\s*CHECK(-NEXT)?:\s*(.*?)\s*$',t,re.M)]
  if not checks or any('{{' in x or '[[' in x for _,x in checks):return no('nonliteral_filecheck')
 elif kind=='jsc':
  if not (ASSERT.search(t) or THROW.search(t)):return no('no_self_check')
  if re.search(r'\b(?:shouldBe|shouldThrow|assertEq|assertSame)\s*\(',t) and not re.search(r'function\s+(?:shouldBe|shouldThrow|assertEq|assertSame)\s*\(',t):return no('external_jsc_helper')
 elif kind=='quickjs':
  if not ASSERT.search(t):return no('no_self_check')
  if '__loadScript' in scan:return no('optional_loader_requires_review')
 return r|dict(status='eligible',reason='portable_synchronous_contract',headers=headers,posts=posts,expected=expected,checks=checks,strict=bool(DIRECTIVE.search(t)),printing=bool(re.search(r'\bprint\s*\(',t)) or kind=='webkit')
def official_test262():
 # Reuse the already-audited scenario enumeration and metadata contract.
 import sys
 sys.path.insert(0,'/mnt/temp/jx-release-current-20261126-1115')
 import native_supervisor_v2 as native
 import trusted_verify as base
 for rel,mode in native.plan(T262):
  p=T262/rel;raw=p.read_bytes();m=base.metadata(raw);flags=set(m.get('flags',[]))
  r=dict(suite='test262',file=rel,scenario=mode,path=str(p),kind='test262',source_sha256=hashlib.sha256(raw).hexdigest(),status='deferred',reason='official_native_supervisor_required')
  # Exact phase/typed exception, asynchronous and module goals stay in the
  # existing authoritative Test262 runner. This is an additional portable
  # differential lane, not a replacement for official scenario results.
  if mode=='module' or m.get('negative') or flags & {'async','CanBlockIsFalse','CanBlockIsTrue'} or '$262' in raw.decode('utf-8','replace'):
   yield r;continue
  try:t=raw.decode('utf-8')
  except UnicodeError:yield r;continue
  if HOST.search(t) or ASYNC.search(t) or NATIVE.search(t) or len(raw)>512000:
   yield r;continue
  names=[] if 'raw' in flags else list(dict.fromkeys(['assert.js','sta.js']+list(m.get('includes',[]))))
  if any(not (T262/'harness'/n).is_file() for n in names):yield r;continue
  yield r|dict(status='eligible',reason='portable_positive_test262',headers=[str(T262/'harness'/n) for n in names],posts=[],checks=[],expected=None,strict=(mode=='strict mode' or bool(DIRECTIVE.search(t))),strict_prefix=mode=='strict mode',printing=bool(re.search(r'\bprint\s*\(',t)))

def inventory(suites=None):
 for name,(root,kind) in SPECS.items():
  if suites and name not in suites:continue
  if not root.is_dir():continue
  if kind=='test262':
   yield from official_test262();continue
  for p in sorted(root.rglob('*.js')):
   if not p.is_file() or p.is_symlink() or '.git' in p.parts or 'node_modules' in p.parts:continue
   if name.endswith('-compiler') and kind=='compiler' and 'hermes' in p.relative_to(root).parts[:1]:continue
   yield case(name,p,root,kind)
