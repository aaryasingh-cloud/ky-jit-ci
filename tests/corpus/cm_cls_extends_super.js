class A { constructor(){ this.a=1; } } class B extends A { constructor(){ super(); this.b=2; } } let b=new B(); print(b.a); print(b.b);
