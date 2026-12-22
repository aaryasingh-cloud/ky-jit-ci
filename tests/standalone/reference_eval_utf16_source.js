function eq(a,b){if(a!==b)throw Error("expected "+JSON.stringify(b)+" got "+JSON.stringify(a));}
let lone=String.fromCharCode(0xd800), trail=String.fromCharCode(0xdc01);
eq(eval("/"+lone+"/").source,lone);
eq(eval("/\\"+lone+"/").source,"\\"+lone);
eq(eval("/"+lone+"/").test(lone),true);
eq(eval("var evalRaw='"+lone+"';evalRaw"),lone);
eq(eval("'"+trail+"'"),trail);
eq(eval("typeof /*"+lone+"*/ 1"),"number");
for(let flags of ["","u"]){for(let s of [lone,trail]){
 let ok=false;try{eval("/(?<a"+s+">.)/"+flags)}catch(e){ok=e instanceof SyntaxError;}eq(ok,true);
}}
eq(new RegExp("\\/").source,"\\/");
eq(new RegExp("[/]").source,"[/]");
eq(new RegExp("\\\n").source,"\\n");
eq(/(?<=(b+))c/.exec("bbbbc")[1],"bbbb");
eq(/(?<=([ab]+)([bc]+))$/.exec("abc")[1],"a");
print("REFERENCE_EVAL_UTF16_SOURCE_OK");
