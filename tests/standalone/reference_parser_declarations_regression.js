function check(b){if(!b)throw Error("declaration grammar mismatch");}
function syntaxError(s){try{new Function(s);}catch(e){return e instanceof SyntaxError;}return false;}
function* g(){yield 1;}
function* g(){yield 2;}
check(g().next().value===2);
function h(){function* a(){yield 1;}var a;function a(){return 3;}return a();}
check(h()===3);
check(syntaxError("{function* g(){} function* g(){}}"));
check(syntaxError("{var g; function* g(){}}"));
check(syntaxError("let g; function* g(){}"));
check(syntaxError("'use strict'; let: 1;"));
check(syntaxError("x: x: 1;"));
check(syntaxError("l\\u0065t: let: 1;"));
var n=0;
l\u0065t: of: for(var i=0;i<3;i++){if(i===1)continue let;n++;}
check(n===2);
undefined: {break undefined; throw Error("unreachable");}
print("parser-declarations-ok");
