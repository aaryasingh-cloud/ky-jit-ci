function check(actual,expected,label) {
 if(JSON.stringify(actual)!==JSON.stringify(expected)) {
  throw new Error(label+" got="+JSON.stringify(actual)+" want="+JSON.stringify(expected));
 }
}
check("A😀B😀".split("😀"),["A","B",""],"well-formed Unicode separator");
check("😀".split("😀"),["",""],"exact supplementary match");
check("é中 café 中".split("中"),["é"," café ",""],"CJK separator");
check("ababa".split("aba"),["","ba"],"nonoverlapping separator");
check("aaaaa".split("aa"),["","","a"],"overlapping pattern must not overlap");
check("aaa".split("a",2),["",""],"limit truncates output");
check("a--b--".split("--",3),["a","b",""],"trailing empty segment");
check("a--b--".split("--",2),["a","b"],"limit truncates trailing empty");
check("a--b".split("--",0),[],"zero limit");
check("a--b".split("--",Infinity),[],"Infinity ToUint32");
check("a--b".split("--",-1),["a","b"],"negative limit ToUint32");
check("a--b".split("--",1.9),["a"],"fractional limit");
check("a--b".split("--",true),["a"],"Boolean limit");
check("a--b".split("--",false),[],"false limit");
check("".split("a"),[""],"empty receiver nonempty separator");
check("".split(""),[],"empty receiver empty separator fallback");
check("😀".split("\uD83D"),["","\uDE00"],"high surrogate needle fallback");
check("😀".split("\uDE00"),["\uD83D",""],"low surrogate needle fallback");
check("😀".split(""),["\uD83D","\uDE00"],"empty separator UTF-16 units");
check("\uD800a".split("a"),["\uD800",""],"ill-formed receiver fallback");
print("AGENT3_UNICODE_SPLIT_REGRESSION_OK");
