let result=0;
let x=11;
function outer() {
 let x=3;
 function inner(){return x;}
 result+=inner();
 {
  let x=7;result+=x;
 }
 return x;
}
result+=outer();
let withObject={x:19};
with(withObject){result+=x;}
result+=x;
try { { y; let y=2; } } catch(e){if(e instanceof ReferenceError)result+=29;}
const fixed=5;result+=fixed;
print(result);
