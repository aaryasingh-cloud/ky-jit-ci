/*---
description: native evidence control 07-failure-then-success
flags: [async]
---*/
$DONE(new Error("bad")); $DONE();
