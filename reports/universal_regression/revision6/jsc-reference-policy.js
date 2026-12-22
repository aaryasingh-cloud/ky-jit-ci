// This helper is valid ONLY in the dedicated nonoptimizing semantic lane.
// The JX reference interpreter cannot inline guest machine code and has
// no DFG/FTL tiers. The independent d8/SM processes disable JIT explicitly.
// These functions implement only the observed return-value contract of the
// JSC setters under that already-enforced policy. They are NOT JIT stubs,
// and MUST NOT be installed in any optimizing-tier certification run.
var testLoopCount = 10000;
function noInline(value) {}
function noDFG(value) {}
function noFTL(value) {}
