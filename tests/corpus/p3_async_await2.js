// P3: async/await - more cases
async function fetch1() { return 1; }
async function fetch2() { return 2; }
async function main() {
    let a = await fetch1();
    let b = await fetch2();
    print(a + b);
    try {
        throw new Error("async error");
    } catch (e) {
        print("caught: " + e.message);
    }
}
main();