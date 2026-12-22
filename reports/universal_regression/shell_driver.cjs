// Node/Bun script-goal adapter: do not wrap the test in a CommonJS function.
const fs = require('node:fs'), vm = require('node:vm');
globalThis.print = (...args) => console.log(...args);
for (const file of process.argv.slice(2)) {
    new vm.Script(fs.readFileSync(file, 'utf8'), { filename: file }).runInThisContext();
}
