function check(v,why){if(!v)throw new Error(why);}
var roots=["","A","z","HELLO world 123!","aBc","I","i","  abc  ","\u0000A\t"];
var forms=["NFC","NFD","NFKC","NFKD"];
for(var i=0;i<roots.length;i++){
  var text=roots[i];
  for(var j=0;j<forms.length;j++){
    check(text.normalize(forms[j])===text,"ASCII normal form "+i+","+j);
  }
  check(text.normalize()===text,"default NFC "+i);
}
check("ABC".toLowerCase()==="abc","ASCII lower");
check("abc".toUpperCase()==="ABC","ASCII upper");
check("I".toLocaleLowerCase("tr")==="\u0131","Turkish lowercase must stay locale-sensitive");
check("i".toLocaleUpperCase("tr")==="\u0130","Turkish uppercase must stay locale-sensitive");
check("\uD800".toLowerCase()==="\uD800","lone high surrogate preserved");
check("\uDC00".toUpperCase()==="\uDC00","lone low surrogate preserved");
var trace=[];
var form={toString:function(){trace.push("form");return "NFC";}};
check("ABC".normalize(form)==="ABC","form object conversion");
check(trace.join(",")==="form","form observable coercion");
var invalid=false;
try{"ASCII".normalize("BAD");}catch(e){invalid=e instanceof RangeError;}
check(invalid,"invalid form must throw");
print("AGENT3_ASCII_NORMALIZE_CASE_REGRESSION_OK");
