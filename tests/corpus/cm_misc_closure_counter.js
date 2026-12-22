function mk(){ let c=0; return function(){ c=c+1; return c; }; } let f=mk(); print(f()); print(f()); print(f());
