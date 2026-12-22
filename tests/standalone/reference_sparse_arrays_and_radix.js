function eq(a,b){if(!Object.is(a,b))throw Error("expected "+String(b)+" got "+String(a));}
let a={length:10000000,0:100,5:undefined,9999999:0,prop:"prop"};
eq(Array.prototype.sort.call(a),a);eq(a[0],0);eq(a[1],100);eq(a[2],undefined);eq(Object.keys(a).join(","),"0,1,2,length,prop");
let x=Array(4294967295);x[1]=0;eq(x.shift(),undefined);eq(x.length,4294967294);eq(x[0],0);eq(1 in x,false);
x[4294967293]=7;eq(x.indexOf(7),4294967293);eq(x.lastIndexOf(0),0);eq(x.includes(undefined),true);eq(x.indexOf(undefined),-1);
x.reverse();eq(x[0],7);eq(x[4294967293],0);eq(x.length,4294967294);
let y={length:10000000,0:2,9999999:1};Array.prototype.sort.call(y,(a,b)=>{y[9999998]=9;return a-b;});eq(y[0],1);eq(y[1],2);eq(9999998 in y,false);
let p={9999998:9};let q=Object.create(p);q.length=10000000;q[0]=1;eq(Array.prototype.indexOf.call(q,9),9999998);
let t={length:10000000};Object.defineProperty(t,"0",{value:2,configurable:false});Object.defineProperty(t,"9999999",{value:1,configurable:false});let thrown=false;try{Array.prototype.sort.call(t)}catch(e){thrown=e instanceof TypeError;}eq(thrown,true);
eq((-0).toString(16),"0");eq(Number.MIN_VALUE.toString(2),"0."+"0".repeat(1073)+"1");eq((1.2345e27).toString(5),"314404114120101444444424000000000000000");
eq((90.12).toString(16),"5a.1eb851eb852");eq((0.1).toString(3),"0.0022002200220022002200220022002201");
print("REFERENCE_SPARSE_ARRAYS_AND_RADIX_OK");
