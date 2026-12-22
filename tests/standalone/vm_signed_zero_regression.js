// Run with JX_FORCE_VM=1; must remain on the VM, not the reference tier.
function check(a,b) { if (!Object.is(a,b)) throw new Error("signed-zero mismatch"); }
check(-0, -0.0);
check(Object.is(-0,0), false);
check(Object.is(0,-0.0), false);
check(Object.is(NaN,NaN), true);
check(1/(-0), -Infinity);
check(1/(0 * -3), -Infinity);
check(1/(-6 % 3), -Infinity);
check(1/(-(-0)), Infinity);
42;
