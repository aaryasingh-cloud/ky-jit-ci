/*---
description: native evidence control 10-real-async-success
flags: [async]
---*/
Promise.resolve(1).then(function(x){assert.sameValue(x,1);}).then($DONE,$DONE);
