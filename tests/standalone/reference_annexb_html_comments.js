function check(v,m){if(!v)throw Error(m);}
let n=0;
<!-- " ` #notCode
n++;
/* inline */ --> ignored
n++;
n += 1;<!-- ignore
0/*
*/ /* more */ --> ignored
n++;
check(n===4,"HTML comment trivia");
check(eval("1<!-- 2")===1,"open comment");
check(eval("-->ignore\n42")===42,"initial close");
check(eval("let k=3;k-->1")===true,"decrement comparison");
check("<!--"==="<!--"&&/-->/.test("-->"),"literal preservation");
print("REFERENCE_ANNEXB_HTML_COMMENTS_OK");
