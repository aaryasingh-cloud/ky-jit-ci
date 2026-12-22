function check(v){if(!v)throw new Error("relational coercion");}
const i=new Temporal.Instant(1n);
for(const f of [()=>i<i,()=>i<=i,()=>i>i,()=>i>=i]){let caught=false;try{f();}catch(e){caught=e instanceof TypeError;}check(caught);}
let log="";
const a={[Symbol.toPrimitive](h){log+="a"+h;return 1;}},b={valueOf(){log+="b";return 2;}};
check(a<b&&log==="anumberb");log="";check(!(a>b)&&log==="anumberb");
let marker={},same=false;try{({valueOf(){throw marker;}})<({valueOf(){throw new Error("must not execute");}});}catch(e){same=e===marker;}check(same);
check(({valueOf(){return "a";}})<({valueOf(){return "b";}}));
check(({valueOf(){return 3n;}})>2);
print("AGENT4_RELATIONAL_COERCION_OK");
