function eq(a,b){if(!Object.is(a,b))throw Error("expected "+String(b)+" got "+String(a));}
var reads=0;var obj={valueOf(){reads++;return null;}};
eq(null==obj,false);eq(obj==undefined,false);eq(reads,0);eq(0==obj,false);eq(reads,1);
var sym=Symbol();eq(sym==true,false);eq(false==sym,false);eq(sym!=false,true);
eq(true==1,true);eq(false=="0",true);eq(true==null,false);eq(true==undefined,false);
eq(sym=={valueOf(){return sym}},true);eq({}==function(){},false);
eq("1+2".replace("1+2","$&+3"),"1+2+3");eq(")".replace(")","*$&*"),"*)*");
eq("abc".replace("b","$$-$&-$`-$'-$1"),"a$-b-a-c-$1c");
eq("😀x".replace("x",function(m,p){return p}),"😀2");
eq("abc".replace("b",function(){return {toString(){return "X"}}}),"aXc");
eq("abc".replace("z","$&"),"abc");eq("abc".replace("","$&X"),"Xabc");
print("external-semantics-ok");
