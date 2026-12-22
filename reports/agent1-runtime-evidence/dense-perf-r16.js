var a=[0,1,2,3,4,5,6,7],sum=0;
for(var i=0;i<200000;i++){a[i%8]=i;sum+=a[i%8];}
print(sum);
