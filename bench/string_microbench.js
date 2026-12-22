// String microbenchmark for profiling string operations
// Run with: taskset -c 10 /mnt/temp/cargo-target/debug/jx bench/string_microbench.js

function bench(name, fn, iterations) {
    const start = Date.now();
    let result;
    for (let i = 0; i < iterations; i++) {
        result = fn();
    }
    const end = Date.now();
    print(name + ": " + (end - start) + "ms, result=" + result);
    return end - start;
}

// Concat loops
bench("concat_loop_1k", () => {
    let s = "";
    for (let i = 0; i < 1000; i++) {
        s += "a";
    }
    return s.length;
}, 100);

bench("concat_loop_10k", () => {
    let s = "";
    for (let i = 0; i < 10000; i++) {
        s += "x";
    }
    return s.length;
}, 10);

bench("concat_multi_arg", () => {
    let s = "hello";
    for (let i = 0; i < 1000; i++) {
        s = s.concat(" ", "world", "!", String(i));
    }
    return s.length;
}, 50);

// indexOf / search
const haystack = "a".repeat(10000) + "needle" + "b".repeat(10000);
bench("indexOf_found", () => haystack.indexOf("needle"), 10000);
bench("indexOf_not_found", () => haystack.indexOf("xyz"), 10000);
bench("lastIndexOf_found", () => haystack.lastIndexOf("needle"), 10000);
bench("lastIndexOf_not_found", () => haystack.lastIndexOf("xyz"), 10000);

// charAt / charCodeAt / codePointAt / at
const testStr = "hello world 😀 café 東京";
bench("charAt_loop", () => {
    let sum = 0;
    for (let i = 0; i < testStr.length; i++) {
        sum += testStr.charCodeAt(i);
    }
    return sum;
}, 10000);

bench("codePointAt_loop", () => {
    let sum = 0;
    for (let i = 0; i < testStr.length; i++) {
        sum += testStr.codePointAt(i) || 0;
    }
    return sum;
}, 10000);

bench("at_loop", () => {
    let sum = 0;
    for (let i = -testStr.length; i < testStr.length * 2; i++) {
        const ch = testStr.at(i);
        if (ch) sum += ch.charCodeAt(0);
    }
    return sum;
}, 10000);

// slice / substring / substr
bench("slice_loop", () => {
    let s = "";
    for (let i = 0; i < 1000; i++) {
        s += testStr.slice(0, 5) + testStr.slice(-5) + testStr.slice(2, 8);
    }
    return s.length;
}, 100);

bench("substring_loop", () => {
    let s = "";
    for (let i = 0; i < 1000; i++) {
        s += testStr.substring(0, 5) + testStr.substring(2, 8);
    }
    return s.length;
}, 100);

bench("substr_loop", () => {
    let s = "";
    for (let i = 0; i < 1000; i++) {
        s += testStr.substr(0, 5) + testStr.substr(-5) + testStr.substr(2, 6);
    }
    return s.length;
}, 100);

// Comparison
const str1 = "hello world";
const str2 = "hello world";
const str3 = "hello world!";
bench("strict_eq_loop", () => {
    let count = 0;
    for (let i = 0; i < 100000; i++) {
        if (str1 === str2) count++;
        if (str1 === str3) count++;
    }
    return count;
}, 10);

bench("localeCompare_loop", () => {
    let sum = 0;
    for (let i = 0; i < 10000; i++) {
        sum += str1.localeCompare(str2);
        sum += str1.localeCompare(str3);
    }
    return sum;
}, 100);

// Template literals / string building
bench("template_literal_loop", () => {
    let s = "";
    for (let i = 0; i < 10000; i++) {
        s = `Item ${i}: hello world`;
    }
    return s.length;
}, 10);

bench("string_build_loop", () => {
    let s = "";
    for (let i = 0; i < 1000; i++) {
        s += "prefix_" + i + "_suffix";
    }
    return s.length;
}, 100);

// trim / trimStart / trimEnd
const trimStr = "  \t\n  hello world  \r\n  ";
bench("trim_loop", () => {
    let s = "";
    for (let i = 0; i < 10000; i++) {
        s += trimStr.trim() + trimStr.trimStart() + trimStr.trimEnd();
    }
    return s.length;
}, 100);

// repeat
bench("repeat_loop", () => {
    let s = "";
    for (let i = 0; i < 1000; i++) {
        s += "ab".repeat(100);
    }
    return s.length;
}, 100);

// split
const splitStr = "a,b,c,d,e,f,g,h,i,j".repeat(100);
bench("split_loop", () => {
    let count = 0;
    for (let i = 0; i < 1000; i++) {
        count += splitStr.split(",").length;
    }
    return count;
}, 100);

// replace / replaceAll
bench("replace_loop", () => {
    let s = "";
    for (let i = 0; i < 1000; i++) {
        s += "hello world".replace("world", "there");
    }
    return s.length;
}, 100);

bench("replaceAll_loop", () => {
    let s = "";
    for (let i = 0; i < 1000; i++) {
        s += "a,b,c,d".replaceAll(",", ";");
    }
    return s.length;
}, 100);

// includes / startsWith / endsWith
bench("includes_loop", () => {
    let count = 0;
    for (let i = 0; i < 10000; i++) {
        if ("hello world".includes("world")) count++;
        if ("hello world".includes("xyz")) count++;
    }
    return count;
}, 100);

bench("startsWith_loop", () => {
    let count = 0;
    for (let i = 0; i < 10000; i++) {
        if ("hello world".startsWith("hello")) count++;
        if ("hello world".startsWith("world")) count++;
    }
    return count;
}, 100);

bench("endsWith_loop", () => {
    let count = 0;
    for (let i = 0; i < 10000; i++) {
        if ("hello world".endsWith("world")) count++;
        if ("hello world".endsWith("hello")) count++;
    }
    return count;
}, 100);

print("Microbenchmark complete");