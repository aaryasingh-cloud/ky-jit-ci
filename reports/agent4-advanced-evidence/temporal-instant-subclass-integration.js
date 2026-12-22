function check(v){if(!v)throw new Error("Instant subclass");}
const I=Temporal.Instant;
class D extends I {}
const d=new D(5n);check(d.epochNanoseconds===5n&&d instanceof D&&d instanceof I);
check(Object.getPrototypeOf(d)===D.prototype);
check(Object.getPrototypeOf(d.add({nanoseconds:1}))===I.prototype);
let calls=0;
class E extends I {constructor(){super({valueOf(){calls++;return 9n;}});}}
check(new E().epochNanoseconds===9n&&calls===1);
function F(){}
const f=Reflect.construct(I,[7n],F);
check(Object.getPrototypeOf(f)===F.prototype&&I.prototype.equals.call(f,new I(7n)));
let marker={},ok=false;
const bound=Object.defineProperty(function(){}.bind(),"prototype",{get(){throw marker;}});
try{Reflect.construct(I,[0n],bound);}catch(e){ok=e===marker;}check(ok);
print("AGENT4_INSTANT_SUBCLASS_OK");
