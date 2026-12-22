// P2: regex - more cases
let re = /(\d+)-(\d+)/;
let match = "2024-01-01".match(re);
print(match[1], match[2]);
print("test".replace(/t/g, "T"));
print("a,b,c".split(/,/));
print(/test/.exec("testing"));