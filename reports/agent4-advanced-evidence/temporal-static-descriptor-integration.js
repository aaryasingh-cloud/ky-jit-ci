function check(v){if(!v)throw new Error("static descriptor");}
const I=Temporal.Instant, k="fromEpochNanoseconds", original=Object.getOwnPropertyDescriptor(I,k);
I[k]=17;check(I[k]===17 && Object.getOwnPropertyDescriptor(I,k).value===17);
check(delete I[k]);check(I[k]===undefined && !I.hasOwnProperty(k));
Object.defineProperty(I,k,original);check(I[k](9n).epochNanoseconds===9n);
let received;Object.defineProperty(I,k,{get(){received=this;return 4;},configurable:true});
check(I[k]===4 && received===I);
class D extends I{};check(D[k]===4 && received===D);
Object.defineProperty(I,k,{value:5,writable:false,configurable:false});
check(!Reflect.set(I,k,8));check(!Reflect.deleteProperty(I,k));check(I[k]===5);
print("AGENT4_STATIC_DESCRIPTOR_OK");
