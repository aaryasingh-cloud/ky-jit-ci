function check(v,m){if(!v)throw new Error(m);}
check(eval("9; switch(1){case 1:{3;break;}}")===3,"switch break carries statement value");
check(eval("do{switch(1){case 1:{6;continue;}}}while(false)")===6,"switch continue carries value");
check(eval("do{try{1}finally{42;break}}while(false)")===42,"finally overrides completion");
check(eval("for(var i=0;i<2;i++){if(i){try{throw null}catch(e){break}} 'bad';}")===undefined,"empty catch completion updated");
check(eval("for(var x of [1]){7;break}")===7,"for-of break");
check(eval("for(var x in {a:1}){8;continue}")===8,"for-in continue");
check(eval("4; {let x=1;} ;")===4,"empty declaration and empty statement");
check(eval("4; {5;let x=1;}")===5,"statement list retains last nonempty");
check(eval("4; undefined;")===undefined,"explicit undefined not empty");
check(eval("outer:for(var i=0;i<2;i++){7;break;}")===7,"unlabelled break inside labelled loop");
print("REFERENCE_COMPLETION_OK");
