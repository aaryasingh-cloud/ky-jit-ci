function same(a,b){if(!Object.is(a,b))throw Error("unexpected "+String(a)+" != "+String(b));}
function syntaxError(s){var caught=false;try{new Function(s)}catch(e){caught=e instanceof SyntaxError;}same(caught,true);}
function typeError(f){var caught=false;try{f()}catch(e){caught=e instanceof TypeError;}same(caught,true);}
typeError(()=>Math.max(...0));
typeError(()=>[...1]);
same(Object.keys({...1n}).length,0);
same(0b1.toString(),"1");
same(0o17.toString(),"15");
syntaxError("1.toString()");
syntaxError("var x = 00.5;");
var using;
for(using of [1,2,3]){}
same(using,3);
syntaxError("switch(1){case 1: using x=null;}");
var log="";
switch(1){
 case 1:{
   using r = {[Symbol.dispose](){log+="d";}};
   log+="b";
   break;
 }
}
same(log,"bd");
switch(1){case 1:function f(){using x=null;return 9;}same(f(),9);}
var count=0;
do{count++}while(false) count++;
same(count,2);
print("parser-lexical-regression-ok");
