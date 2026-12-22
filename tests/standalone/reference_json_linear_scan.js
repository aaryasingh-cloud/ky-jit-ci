function check(v,m){if(!v)throw new Error(m)}
let records=Array.from({length:5000},(_,i)=>({i,s:'x😀'+i,b:i%2===0,v:[i,null,{x:i*2}]}));
let text=JSON.stringify(records);
let round=JSON.parse(text);
check(round[4999].v[2].x===9998,"large UTF-8 JSON data");
check(JSON.stringify(round)===text,"exact roundtrip");
check(JSON.parse('"aé😀\\t\\\"\\\\z"')==='aé😀\t"\\z',"escaped boundaries");
let trace=[];
check(JSON.parse('{"x":"abcé"}',(k,v,ctx)=>{if(k==="x")trace.push(ctx.source);return v;}).x==="abcé","reviver");
check(trace[0]==='"abcé"',"reviver source range");
let bad=false;try{JSON.parse('"raw\tcontrol"')}catch(e){bad=e instanceof SyntaxError}
check(bad,"unescaped control is invalid");
print("REFERENCE_JSON_LINEAR_SCAN_OK");
