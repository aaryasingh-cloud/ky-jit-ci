'use strict';

const ConsoleAgent = require('../ConsoleAgent');
const fs = require('fs');
const path = require('path');
const uniqueTempDir = require('unique-temp-dir');

class JXAgent extends ConsoleAgent {
  constructor(options) {
    super(options);
    this.lastExitCode = 0;
    this.lastSignal = null;
  }

  async evalScript(code, options = {}) {
    this.moduleGoal = !!(options.module || (code && code.attrs && code.attrs.flags && code.attrs.flags.module));
    this.testFile = code && code.file;
    this.fixtureMode = !!(this.testFile && (this.moduleGoal || /\bimport\s*(?:[.(]|["'])|\bimportValue\s*\(/.test(code.contents)));
    this.prelude = null;
    if (this.moduleGoal && code.insertionIndex >= 0) {
      let header = code.contents.slice(0, code.insertionIndex);
      if (code.scenario === 'strict mode') header = header.replace(/^"use strict";\n/, '');
      this.prelude = super.compile(header, {async: true});
      code = {...code, contents: code.contents.slice(code.insertionIndex), insertionIndex: 0};
    }
    // Each module graph has a fresh file namespace. No stale fixtures.
    const old = this[Symbol.for('tp')];
    const dir = uniqueTempDir();
    this[Symbol.for('tp')] = dir;
    try { return await super.evalScript(code, options); }
    finally {
      fs.rmSync(dir, {recursive: true, force: true});
      this[Symbol.for('tp')] = old;
    }
  }

  compile(code, options) {
    if (this.moduleGoal && this.prelude !== null) return code;
    return super.compile(code, options);
  }

  async createChildProcess(args = [], options = {}) {
    const flags = this.moduleGoal ? ['--module'] : [];
    const dir = path.dirname(args[0]);
    if (this.fixtureMode) {
      const sourceDir = path.dirname(this.testFile);
      for (const entry of fs.readdirSync(sourceDir, {withFileTypes: true})) {
        if (entry.isFile() && entry.name.includes('_FIXTURE')) {
          fs.copyFileSync(path.join(sourceDir, entry.name), path.join(dir, entry.name));
        }
      }
    }
    if (this.prelude !== null) {
      const prelude = path.join(dir, '.jx-host-prelude.js');
      fs.writeFileSync(prelude, this.prelude);
      flags.push('--prelude', prelude);
    }
    const child = await super.createChildProcess([...flags, ...args], options);
    if (child) {
      this.lastExitCode = null;
      this.lastSignal = null;
      child.on('close', (code, signal) => {
        this.lastExitCode = code;
        this.lastSignal = signal;
      });
    }
    return child;
  }

  normalizeResult(result) {
    // Non-zero exit without a recognizable JS exception must fail.
    if (this.lastSignal) {
      result.stderr += '\nError: JX terminated by ' + this.lastSignal;
    } else if (this.lastExitCode !== 0 &&
               this.lastExitCode !== null &&
               !this.javascriptError(result.stderr + '\n' + result.stdout)) {
      result.stderr += '\nError: JX exited with code ' + this.lastExitCode;
    }
    return result;
  }

  javascriptError(output) {
    // Only recognize actual JS exception reports or parser diagnostics.
    const typed = output.match(
      /\b(SyntaxError|TypeError|ReferenceError|RangeError|EvalError|URIError|AggregateError):\s*([^\r\n|]*)/
    );
    if (typed) return {name: typed[1], message: typed[2]};

    // JX parser errors include a source line and column.
    const syntax = output.match(
      /jx:\s*\d+:\d+:\s*([^\r\n]*)/
    );
    if (syntax) return {name: 'SyntaxError', message: syntax[1]};

    return null;
  }

  parseError(output) {
    const err = this.javascriptError(output);
    if (err) return {...err, stack: []};

    const fallback = output.match(/(?:^|\n)Error:\s*([^\r\n]*)/);
    return fallback
      ? {name: 'Error', message: fallback[1], stack: []}
      : null;
  }
}

// Minimum host interface, not a substitute for real realm/module support.
JXAgent.runtime = `
// Retain the VM-supplied host agent while installing the test262 host API.
var $262 = {
  agent: globalThis.$262 && globalThis.$262.agent,
  global: globalThis,
  destroy: function () {},
  evalScript: function (source) { return (0, eval)(source); },
  // Preserve the VM's existing distinct-realms implementation.
  createRealm: globalThis.$262 && typeof globalThis.$262.createRealm === "function"
    ? globalThis.$262.createRealm
    : function () { throw new Error("JX host createRealm bridge unavailable"); },
  // Retain the engine VM's real detach operation rather than a host stub.
  detachArrayBuffer: globalThis.$262 && typeof globalThis.$262.detachArrayBuffer === "function"
    ? globalThis.$262.detachArrayBuffer
    : function (buffer) { throw new Error("JX host detachArrayBuffer bridge unavailable"); }
};
`;

module.exports = JXAgent;
