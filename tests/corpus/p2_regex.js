// P2: regex
let re = /hello (world)/i;
let match = "Hello World".match(re);
print(match[0]);
print(match[1]);
print(/test/.test("testing"));
print("hello world".replace(/world/, "there"));