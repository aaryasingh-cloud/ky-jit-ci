function check(v){if(!v)throw Error("private scope mismatch");}
class Outer {
  method() {
    return class Inner {
      read(x){return x.#later;}
    };
  }
  #later=42;
}
var o=new Outer(), I=o.method();
check(new I().read(o)===42);
for(var src of [
  "class C { m(){return class I{m(o){return o.#missing;}};} }",
  "class C {m(){return class I{#x;};} n(o){return o.#x;} }",
  "f()\x60\x60 = 1;", "(f()\x60\x60) = 1;"
]) {
  var rejected=false;
  try{new Function(src);}catch(e){rejected=e instanceof SyntaxError;}
  check(rejected);
}
print("nested-private-ok");
