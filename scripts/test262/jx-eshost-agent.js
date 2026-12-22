'use strict';

const ConsoleAgent = require('../ConsoleAgent');

class JXAgent extends ConsoleAgent {
  constructor(options) {
    super(options);
    this.lastExitCode = 0;
    this.lastSignal = null;
  }

  async createChildProcess(args = [], options = {}) {
    const child = await super.createChildProcess(args, options);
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
  // %IsHTMLDDA% is a callable host exotic with typeof "undefined" and
  // falsy/nullish behavior. It is NOT JavaScript undefined. Retain the VM's
  // original value rather than dropping the hook on runtime replacement.
  IsHTMLDDA: globalThis.$262 && globalThis.$262.IsHTMLDDA,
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
