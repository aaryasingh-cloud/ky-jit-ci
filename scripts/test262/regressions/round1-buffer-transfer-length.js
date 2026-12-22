for (var n of ['transfer','transferToFixedLength','transferToImmutable']) {
 var fn=ArrayBuffer.prototype[n];
 var d=Object.getOwnPropertyDescriptor(fn,'length');
 if(typeof fn!=='function'||fn.length!==0||!d||d.value!==0||d.writable||d.enumerable||!d.configurable)throw Error('invalid '+n+' function length');
}
print('BUFFER_TRANSFER_LENGTH_OK');
