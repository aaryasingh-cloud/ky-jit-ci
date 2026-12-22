function same(a,b){if(!Object.is(a,b))throw new Error("mismatch: "+String(a)+" != "+String(b));}
var log="";
function f(){log+="f";return 0;}
function g(){log+="g";return 1;}
function check(fn){log="";var caught=false;try{fn();}catch(e){caught=e instanceof ReferenceError;}same(caught,true);same(log,"f");}
check(function(){f()=g();});
check(function(){f()+=g();});
check(function(){f()++;});
check(function(){++f();});
check(function(){for(f() in {x:1}){}});
check(function(){for(f() of [1]){}});
log="";
for(f() of []){}
same(log,"");
log="";
for(var x=(log+="i",42) in (log+="r",{})){}
same(x,42);same(log,"ir");
var out="";
a:b:for(var i=0;i<5;i++){if(i===2)continue a;out+=i;}
same(out,"0134");
out="";
a:b:for(var i=0;i<5;i++){for(var j=0;j<2;j++){if(i===2)continue a;out+=i;break;}}
same(out,"0134");
for(var source of ["'use strict'; f()=1;", "f() ||= 1;", "1n=2;", "for(let x=1 in {}){}", "for(var x=1 of []){}", "a:b:{while(true){continue a;}}"]){
 var rejected=false;try{new Function(source);}catch(e){rejected=e instanceof SyntaxError;}same(rejected,true);
}
print("parser-web-compat-ok");
