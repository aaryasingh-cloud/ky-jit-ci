let result=0;
Promise.reject(new Error("handled")).catch(e=>{result=1;});
Promise.resolve().then(()=>{if(result!==1)throw Error("handler did not run");print("REFERENCE_HANDLED_REJECTION_OK");});
