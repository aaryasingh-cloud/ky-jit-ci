// P3: async/await
async function fetchData() {
    return "data";
}
async function main() {
    let result = await fetchData();
    print(result);
}
main();