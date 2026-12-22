const i=new Temporal.Instant(0n);
let log=[];
const opts=new Proxy({fractionalSecondDigits:"auto",roundingMode:"expand",smallestUnit:"month"},{get(t,k,r){log.push(k);let v=Reflect.get(t,k,r);if(v===undefined)return v;return {get toString(){log.push(k+".get");return function(){log.push(k+".call");return v;}}};}});
try{i.toString(opts);}catch(e){print(e.name,e.message);}
print(log.join("|"));
try{print(/^[$_a-zA-Z][$_a-zA-Z0-9]*$/u.test("fractionalSecondDigits"));}catch(e){print("regexp",e.name,e.message);}
try{print("auto".toString());}catch(e){print("string",e.name,e.message);}
try{let a=[1,2];a.splice(0);print(a.length);}catch(e){print("splice",e.name,e.message);}
