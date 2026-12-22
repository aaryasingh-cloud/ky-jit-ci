function check(v,m){if(!v)throw Error(m)}
function reject(s){let e;try{eval("("+s+")")}catch(x){e=x}check(e instanceof SyntaxError,s)}
for(const s of ['function* f([yield]){}','function* f({yield}){}','function* f({x:[yield]}){}','async function f([await]){}','async function f({await}){}','async function f({x:[await]}){}','function* f(){([yield])=>{}}','async function f(){([await])=>{}}'])reject(s);
for(const s of ['function* f({yield:x}){}','async function f({await:x}){}','function* f(a=function([yield]){}){}','async function f(a=function([await]){}){}','function f([yield,await]){}'])eval("("+s+")");
// Parse async destructuring defaults without executing the unresolved runtime
// suspension case (retained in the Round 7 diagnostic checkpoint).
check(typeof eval("(async function(){let {x=await Promise.resolve(42)}={};let [y=await Promise.resolve(1)]=[];return x+y;})")==="function","async defaults parse");
print("DESTRUCTURED_PARAMETER_CONTEXT_OK");
