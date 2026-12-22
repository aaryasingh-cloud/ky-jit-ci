/*---
description: native evidence control 09-async-assert-failure
flags: [async]
---*/
Promise.resolve().then(function(){assert.sameValue(0,1);}).then($DONE,$DONE);
