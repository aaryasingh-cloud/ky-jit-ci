import pathlib,subprocess,json,hashlib,tempfile,sys
P=pathlib.Path
cases=[
("regex_whitespace_canonical",r"/\p{White_Space}/u;",False,True),
("regex_whitespace_space_alias",r"/\p{space}/u;",False,True),
("regex_whitespace_vendor_alias",r"/\p{WSpace}/u;",False,False),
("regex_whitespace_case_invalid",r"/\p{white_space}/u;",False,False),
("regex_whitespace_negative",r"/\P{White_Space}/u;",False,True),
("regex_whitespace_vendor_negative",r"/\P{WSpace}/u;",False,False),
("regex_invalid_flags",r"/a/uv;",False,False),
("generator_redeclare_script","function* g() {} function* g() {}",False,True),
("generator_redeclare_module","function* g() {} function* g() {}",True,False),
("generator_redeclare_block","{ function* g() {} function* g() {} }",False,False),
("generator_var_script","function* g() {} var g;",False,True),
("generator_let_script","function* g() {} let g;",False,False),
("label_let_sloppy","let: { break let; }",False,True),
("label_let_strict",'"use strict"; let: { break let; }',False,False),
("label_of","of: { break of; }",False,True),
("label_undefined","undefined: { break undefined; }",False,True),
("label_escaped_let",r"l\u0065t: { break l\u0065t; }",False,True),
("label_await_module","await: { break await; }",True,False),
("label_yield_generator","function* g(){yield: { break yield; }}",False,False),
("label_continue_loop","of: while(false){continue of;}",False,True),
("label_continue_nonloop","of: { continue of; }",False,False),
("arrow_slash_division","var f = () => () => {} / 2;",False,False),
("arrow_parenthesized_division","var f = (() => () => {}) / 2;",False,True),
("arrow_regex_next_statement","var f = () => () => {}\n/a/.test('a');",False,True),
("await_exponentiation","async function f(){return await 2 ** 3;}",False,False),
("await_exponentiation_parenthesized","async function f(){return (await 2) ** 3;}",False,True),
("await_rhs_exponentiation","async function f(){return await (2 ** 3);}",False,True),
]
def run(binary,out):
 rows=[]
 with tempfile.TemporaryDirectory() as td:
  d=P(td)
  for name,source,module,expected in cases:
   f=d/(name+('.mjs' if module else '.js'));f.write_text(source)
   ev=d/(name+'.json')
   n=subprocess.run(['node','--check',str(f)],capture_output=True,timeout=15)
   args=[str(binary),'--source',str(f),'--evidence',str(ev),'--parse-only']+(['--module'] if module else [])
   q=subprocess.run(args,capture_output=True,timeout=15)
   e=json.loads(ev.read_text()) if ev.exists() else {}
   actual=e.get('outcome')=='success' and e.get('parse_completed') is True
   typed_rejection=e.get('error_type')=='SyntaxError' and e.get('outcome')!='success'
   ok=actual if expected else typed_rejection
   rows.append(dict(name=name,source=source,module=module,expected=expected,node_accept=n.returncode==0,jx_accept=actual,correct=ok,exit=q.returncode,evidence=e))
 out.write_text(json.dumps(dict(binary=str(binary),sha256=hashlib.file_digest(binary.open('rb'),'sha256').hexdigest(),total=len(rows),correct=sum(r['correct'] for r in rows),rows=rows),indent=2))
 print(out, sum(r['correct'] for r in rows),'/',len(rows))
 for r in rows:
  if not r['correct'] or r['node_accept']!=r['expected']: print(r['name'],'expected',r['expected'],'node',r['node_accept'],'jx',r['jx_accept'],'diagnostic',r['evidence'].get('diagnostic'))
if __name__=='__main__': run(P(sys.argv[1]),P(sys.argv[2]))
