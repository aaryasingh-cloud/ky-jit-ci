function eq(actual,expected,label){
 if(actual!==expected)throw new Error(label+": got "+JSON.stringify(actual)+" expected "+JSON.stringify(expected));
}
eq("aba".replaceAll("a","$&"),"aba","matched text as replacement");
eq("aba".replaceAll("a","$$"),"$b$","escaped dollar");
eq("aba".replaceAll("a","$$&"),"$&b$&","escaped dollar plus ampersand");
eq("aba".replaceAll("a","$$$&"),"$ab$a","escaped dollar then match");
eq("aba".replaceAll("a","$&$&"),"aabaa","doubled match");
eq("A😀B😀".replaceAll("😀","[$&]"),"A[😀]B[😀]","Unicode match");
eq("東京東京".replaceAll("東京","$$"),"$$","Unicode escaped dollars");
eq("X".replace("X","$0"),"$0","zero is literal");
eq("X".replace("X","$1"),"$1","capture one literal without captures");
eq("X".replace("X","$<x>"),"$<x>","named capture literal without captures");
eq("abc".replace("b","$'"),"acc","contextual suffix fallback");
eq("abc".replace("b","$"+String.fromCharCode(96)),"aac","contextual prefix fallback");
eq("abc".replace("b","$$'"),"a$'c","escaped dollar before quote");
eq("abc".replace("b","$$"+String.fromCharCode(96)),"a$"+String.fromCharCode(96)+"c","escaped dollar before backtick");
eq("".replaceAll("","$&"),"","empty receiver and search");
eq("😀".replaceAll("","$&"),"😀","empty search and supplementary");
eq("\uD800a".replaceAll("a","$$"),"\uD800$","ill-formed UTF-16 fallback");
eq("abc".replaceAll("notfound","$&"),"abc","nonmatch unchanged");
var calls=0;
var obj={toString:function(){calls++;return "$&";}};
eq("aba".replaceAll("a",obj),"aba","object replacer conversion");
eq(calls,1,"object replacer conversion count");
var callback=0;
eq("aba".replaceAll("a",function(){callback++;return "X";}),"XbX","functional replacer");
eq(callback,2,"callback count");
print("AGENT3_FIXED_SUBSTITUTION_REGRESSION_OK");
