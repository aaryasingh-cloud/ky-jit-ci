let stage=0;
function test(t,nanos,ms) {
  ++stage; if (!(t instanceof Temporal.Instant)) return stage;
  ++stage; if (t.epochMilliseconds !== ms) return stage;
  ++stage; if (t.epochNanoseconds !== nanos) return stage;
  return 0;
}
let error=0;
error= test(new Temporal.Instant(217175010123456789n),217175010123456789n,217175010123);
if (!error) error=test(new Temporal.Instant("217175010123456789"),217175010123456789n,217175010123);
if (!error) error=test(new Temporal.Instant(-217175010123456789n),-217175010123456789n,-217175010124);
if (!error) error=test(new Temporal.Instant("-217175010123456789"),-217175010123456789n,-217175010124);
if (!error) {
 stage++;
 try { new Temporal.Instant("abc123"); error=stage; } catch(e) { if (!(e instanceof SyntaxError)) error=stage; }
}
if (!error) error=test(new Temporal.Instant(true),1n,0);
if (!error) error=test(new Temporal.Instant(false),0n,0);
error === 0 ? 42 : error;
