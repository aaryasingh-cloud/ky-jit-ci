# Official test262-harness usage (targeted batches during development)

Harness dir: `/tmp/jx-test262-official` (test262-harness ^10 + eshost with a `jx` ConsoleAgent:
`node_modules/eshost/lib/agents/jx.js` — maps exit codes/signals to failures and recognizes
JS errors via `/\b(SyntaxError|TypeError|ReferenceError|RangeError|EvalError|URIError|AggregateError):\s*([^\r\n|]*)/`
on stderr+stdout; `jx: L:C:` parse errors map to SyntaxError).

## Command

```bash
cd /tmp/jx-test262-official
./node_modules/.bin/test262-harness \
  --host-type jx \
  --host-path /mnt/temp/cargo-target/release/jx \
  --test262-dir /home/kumarr/extraction/dataset/test262 \
  --threads 12 --timeout 8000 \
  '/home/kumarr/extraction/dataset/test262/test/language/statements/class/**/*.js' \
  > /tmp/jx-my-batch.log 2>&1
tail -5 /tmp/jx-my-batch.log   # "Ran N tests / X passed / Y failed"
```

## Gotchas (learned the hard way)

- **Never set `JX_TRACE_TIER` in harness runs** — the validator fails any test with non-empty
  stderr. Use `JX_TRACE_TIER=1 jx file.js` only for direct per-file tier sampling.
- Brace patterns `{a,b}` are NOT expanded by the harness glob — pre-expand via the shell
  (`set -f` + absolute paths), or list dirs individually.
- Freeze the binary first (`cp release/jx somewhere`) and pass the frozen copy as
  `--host-path`, recording its sha256 before/after — concurrent debug builds must not
  change the binary mid-run.
- The harness runs each test in default AND strict scenarios; module/async/raw-flagged
  tests are environment-limited (ConsoleAgent runs scripts only).
- jx error strings must be `Name: message` (e.g. `TypeError: …`) to be recognized — the
  em-dash form (`… — TypeError`) is invisible to eshost and counts as an unrecognized exit.
- Oracle runs: same command with `--host-type node --host-path $(which node)`; false-pass
  candidates = jx PASS ∧ node FAIL (triage node-v22 feature gaps vs real bugs).
- Tier reality: test262 one-shot scripts run 100% on the interpreter tier (compiled only
  fires on hot loops under `--profile`); VM tier handles try/throw, generators, classes,
  with, eval.
- Logs from the waves: `/tmp/jx-262-agents/agent{A,B,C}/`, `/tmp/jx-262-agents/round{2,3}/`,
  `/tmp/jx-language-execution.log`.
