function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function freeze(o){o.extra=1;eq(Object.seal(o),o);eq(Object.isSealed(o),true);o.extra=2;eq(o.extra,2);eq(Object.freeze(o),o);eq(Object.isFrozen(o),true);o.extra=3;eq(o.extra,2);o.another=4;eq(o.another,undefined);}
var d=new Date(0);freeze(d);eq(d.getTime(),0);d.setTime(2000);eq(d.getTime(),2000);
var e=new TypeError("msg");freeze(e);eq(e.message,"msg");eq(e.toString(),"TypeError: msg");
var m=new Map();freeze(m);m.set("x",42);eq(m.get("x"),42);eq(m.size,1);
var s=new Set();freeze(s);s.add("x");eq(s.has("x"),true);eq(s.size,1);
var w=new WeakMap(),key={};freeze(w);w.set(key,3);eq(w.get(key),3);
var ws=new WeakSet();freeze(ws);ws.add(key);eq(ws.has(key),true);
print("PASS");
