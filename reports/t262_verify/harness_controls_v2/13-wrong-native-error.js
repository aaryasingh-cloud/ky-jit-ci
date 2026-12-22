/*---
description: native evidence control 13-wrong-native-error
negative:
  phase: runtime
  type: TypeError
---*/
throw new RangeError("wrong");
