/*---
description: native evidence control 04-alias-after-replacement
flags: [async]
---*/
var finish = $DONE; $DONE=function(){}; finish();
