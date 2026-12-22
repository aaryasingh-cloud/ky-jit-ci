/*---
description: native evidence control 08-after-done-rejection
flags: [async]
---*/
$DONE(); Promise.resolve().then(function(){throw new Error("late");});
