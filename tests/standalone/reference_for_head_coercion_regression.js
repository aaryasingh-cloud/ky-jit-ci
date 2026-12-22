function check(v,label){if(!v)throw new Error(label);}
let x=42;
let captured;
for(let [x] of (captured=()=>x, [[1]])){
    check(x===1,"iteration binding");
}
let tdz=false;
try{captured();}catch(e){tdz=e instanceof ReferenceError;}
check(tdz,"destructuring head scope remains TDZ");
check(x===42,"outer binding restored");
let k="outer", read;
for(let k in (read=()=>k,{a:1})){check(k==="a","for-in binding");}
tdz=false;try{read();}catch(e){tdz=e instanceof ReferenceError;}
check(tdz,"for-in head scope remains TDZ");
function f(){}
let proto=Object.create(Function.prototype);
Object.defineProperty(proto,Symbol.toPrimitive,{get(){return ()=>12;}});
Object.setPrototypeOf(f,proto);
check(+f===12,"inherited conversion getter");
Object.defineProperty(f,Symbol.toPrimitive,{value:null});
Object.defineProperty(f,"valueOf",{value:()=>13});
check(+f===13,"null conversion method treated as absent");
check(isFinite("2")&&!isFinite("Infinity"),"global isFinite coercion");
let called=false;
check(isFinite({valueOf(){called=true;return 5;}})&&called,"isFinite observable coercion");
let s=new String("abc");s[5]="de";
check(s[5]==="de"&&Object.getOwnPropertyNames(s).join(",")==="0,1,2,5,length","string exotic ordinary index");
check(typeof new Proxy(Math,{})==="object","namespace proxy not callable");
print("REFERENCE_FOR_HEAD_COERCION_OK");
check(3/2===1.5&&1/(-0)===-Infinity,"fractional division and signed zero");
let big=1n<<200n;
check(big==Number(big)&&big!==Number(big),"exact mixed comparison");
check(big+1n>Number(big)&&Number(big)<big+1n,"no double rounding");
check(!(big<=NaN)&&!(NaN>=big),"NaN unordered");
check(1n!=1.5&&-1n>-1.5&&1n<1.5,"fractional mixed comparison");
check(1n=="0x1"&&1n!="1.0"&&!(1n<"1.5"),"StringToBigInt comparison");
check(BigInt(Math.pow(2,200))===big,"large NumberToBigInt exactness");
print("REFERENCE_EXACT_NUMERIC_OK");
