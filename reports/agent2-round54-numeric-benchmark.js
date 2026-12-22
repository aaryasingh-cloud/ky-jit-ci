let checksum=0;
for(let i=0;i<300000;i++){
 checksum+=(i<2000)?1:0;
 checksum+=(i>=0)?1:0;
 checksum+=(i<=100)?1:0;
 checksum+=(i>100000)?1:0;
}
print(checksum);
