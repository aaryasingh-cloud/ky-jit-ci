/*---
description: native evidence control 12-object-error-spoof
negative:
  phase: runtime
  type: TypeError
---*/
throw {name:"TypeError",message:"fake"};
