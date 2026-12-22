function check(a,b){if(a!==b)throw Error("expected "+b+" got "+a);}
check("Iİ".toLocaleLowerCase("tr"),"ıi");
check("iı".toLocaleUpperCase("az"),"İI");
check("I\u0300".toLocaleLowerCase("lt"),"i\u0307\u0300");
check("i\u0307".toLocaleUpperCase("lt"),"I");
check("I".toLocaleLowerCase(["en","tr"]),"i");
let threw=false;try{"I".toLocaleLowerCase(["en","invalid_tag"]);}catch(e){threw=e instanceof RangeError;}check(threw,true);
check("I\ud800I".toLocaleLowerCase("tr"),"ı\ud800ı");
let counts=[];
let o={toLocaleString:function(a,b){counts.push(arguments.length);counts.push(a);counts.push(b);return "ok";}};
check([o].toLocaleString(),"ok");check(counts.length,3);check(counts[0],2);check(counts[1],undefined);check(counts[2],undefined);
counts=[];check([o].toLocaleString("tr",7,8),"ok");check(counts[0],2);check(counts[1],"tr");check(counts[2],7);
print("REFERENCE_LOCALE_CASING_OK");
