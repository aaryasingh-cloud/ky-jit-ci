function eq(a,b){if(!Object.is(a,b))throw Error("expected "+String(b)+" got "+String(a));}
var x="abc";eq(x.indexOf(x,-1),0);eq(x.indexOf(x,-Infinity),0);eq(x.indexOf(x,NaN),0);eq(x.indexOf(x,Infinity),-1);eq(x.indexOf("",Infinity),3);eq(x.indexOf(x,1),-1);eq(x.slice(-1),"c");eq("😀x".indexOf("x",-1),2);eq("😀x".indexOf("x",1),2);eq(true==1,true);eq(false==0,true);
print("external-indexof-ok");
