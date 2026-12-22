function check(v,m){if(!v)throw Error(m);}
function rejects(f){let yes=false;try{f()}catch(e){yes=e instanceof SyntaxError}check(yes,"syntax rejection")}
let f=Function("return typeof anonymous");check(f()==="undefined","no lexical self-name");check(f.name==="anonymous","display name");
let G=Object.getPrototypeOf(function*(){}).constructor;check(G("yield typeof anonymous")().next().value==="undefined","generator lexical name");
let A=Object.getPrototypeOf(async function(){}).constructor;check(A("return 1").name==="anonymous","async name");
rejects(()=>Function(") { return 1; } //",""));
rejects(()=>Function("/*","*/"));
rejects(()=>Function("","} ) ; (function(){"));
check(Function("a", "b=2","return a+b")(1)===3,"defaults");
let d=Object.getOwnPropertyDescriptor(RegExp.prototype,Symbol.match);check(d.value.name==="[Symbol.match]","symbol metadata");
let b=Array.prototype.slice;delete b.name;check(b.name==="","inherited name");
print("dynamic function grammar ok");
