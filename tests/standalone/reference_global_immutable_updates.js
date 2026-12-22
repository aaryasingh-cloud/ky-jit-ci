function eq(a,b){if(!Object.is(a,b))throw Error("wrong: "+a+" != "+b);}
let failed=0;
for(let body of ['"use strict"; NaN--;','"use strict"; Infinity++;','"use strict"; undefined=1;','"use strict"; NaN=2;','"use strict"; ({x:NaN}={x:3});']){
 try{new Function(body)();}catch(e){if(e instanceof TypeError)failed++;}
}
eq(failed,5);eq(NaN,0/0);eq(Infinity,1/0);eq(undefined,void 0);
new Function('NaN=2; Infinity=3; undefined=4;')();eq(NaN,0/0);eq(Infinity,1/0);eq(undefined,void 0);
eq((new Function('"use strict"; let NaN=4; NaN--; return NaN;'))(),3);
print("REFERENCE_GLOBAL_IMMUTABLE_BINDINGS_OK");
