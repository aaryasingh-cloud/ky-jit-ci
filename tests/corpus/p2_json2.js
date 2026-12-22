// P2: JSON - more cases
let arr = [1, "two", {three: 3}];
let json = JSON.stringify(arr, null, 2);
print(json);
let parsed = JSON.parse('[1, "two", {"three": 3}]');
print(parsed[0], parsed[1], parsed[2].three);