function assertEq(a,b,m){ if(a!==b) throw new Error(m+': '+a+' !== '+b); }
assertEq(String.prototype.toLocaleUpperCase.length,0,'prototype toLocaleUpperCase length');
assertEq(String.prototype.toLocaleLowerCase.length,0,'prototype toLocaleLowerCase length');
assertEq(String.prototype.toUpperCase.length,0,'prototype toUpperCase length');
assertEq(String.prototype.toLowerCase.length,0,'prototype toLowerCase length');
assertEq(('function').toLocaleUpperCase.length,0,'primitive toLocaleUpperCase length');
assertEq(('function').toLocaleLowerCase.length,0,'primitive toLocaleLowerCase length');
assertEq(('function').toUpperCase.length,0,'primitive toUpperCase length');
assertEq(('function').toLowerCase.length,0,'primitive toLowerCase length');
assertEq(('abc').slice.length,2,'primitive slice length');
assertEq(('abc').indexOf.length,1,'primitive indexOf length');
print('REFERENCE_STRING_FUNCTION_METADATA_OK');
