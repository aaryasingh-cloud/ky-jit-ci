function check(condition,label){if(!condition)throw new Error(label);}
var sources=["","abc","a😀b","😀😀😀","é中 café",
 "👩‍👧👦👩‍👧👦","αβ😀 café 東京 Ω🚀","🏵️x🏵️",
 "e\u0301a","a\uD800b","\uDC00x\uD800"];
var cases=0;
for(var i=0;i<sources.length;i++){
 var s=sources[i],len=s.length;
 for(var k=1;k<=len+32;k++){
  var expected=k<=len?s.charAt(len-k):undefined;
  var got=s.at(-k);
  check(got===expected,"reverse at source="+i+" fromEnd="+k);
  cases++;
 }
}
var large="αβ😀 café 東京 Ω🚀 zk ".repeat(80);
for(var k=1;k<=large.length+10;k++){
 var expected=k<=large.length?large.charAt(large.length-k):undefined;
 check(large.at(-k)===expected,"large reverse at k="+k);
 cases++;
}
print("ROUND9_REVERSE_AT_JS_REGRESSION_PASS "+cases);
