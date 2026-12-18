"use strict";
function checkQasm(receipt){
  let checks=0;const assert=(b,msg)=>{if(!b)throw Error(msg);checks++};
  function evaluate(program,mask){
    let n=0,r=[],im=[],measured=0;
    for(const line of program.trim().split("\n")){
      let m;
      if(line==="OPENQASM 2.0;"||line==='include "qelib1.inc";'||/^creg c\[\d+\];$/.test(line))continue;
      if(m=line.match(/^qreg q\[(\d+)\];$/)){n=+m[1];assert(n>0&&n<12,"register");r=Array(2**n).fill(0);im=r.slice();r[0]=1;continue;}
      if(m=line.match(/^measure q\[(\d+)\] -> c\[(\d+)\];$/)){assert(m[1]===m[2],"classical mapping");measured|=1<<+m[1];continue;}
      assert(measured===0,"gates must precede measurement");
      if(m=line.match(/^cx q\[(\d+)\],q\[(\d+)\];$/)){
        const c=1<<+m[1],t=1<<+m[2];assert(c!==t,"distinct qubits");
        for(let j=0;j<r.length;j++)if((j&c)&&!(j&t)){const k=j|t;[r[j],r[k]]=[r[k],r[j]];[im[j],im[k]]=[im[k],im[j]];}continue;
      }
      if(m=line.match(/^rz\((-?\d+)\*pi\/(\d+)\) q\[(\d+)\];$/)){
        const a=Number(m[1])*Math.PI/Number(m[2])/2,b=1<<+m[3];
        for(let j=0;j<r.length;j++){const phase=j&b?a:-a,c=Math.cos(phase),s=Math.sin(phase),x=r[j],y=im[j];r[j]=c*x-s*y;im[j]=s*x+c*y;}continue;
      }
      if(m=line.match(/^(h|x|z|s|sdg) q\[(\d+)\];$/)){
        const op=m[1],b=1<<+m[2];
        for(let j=0;j<r.length;j++){
          if(op==="h"||op==="x"){
            if(j&b)continue;const k=j|b;
            for(const a of [r,im]){const x=a[j],y=a[k];if(op==="x"){a[j]=y;a[k]=x;}else{a[j]=(x+y)*Math.SQRT1_2;a[k]=(x-y)*Math.SQRT1_2;}}
          }else if(j&b){
            const x=r[j],y=im[j];if(op==="z"){r[j]=-x;im[j]=-y;}else if(op==="s"){r[j]=-y;im[j]=x;}else{r[j]=y;im[j]=-x;}
          }
        }continue;
      }
      throw Error("Unsupported QASM: "+line);
    }
    assert(measured===mask,"readout mask");
    let prob=0,value=0;
    for(let j=0;j<r.length;j++){
      const p=r[j]*r[j]+im[j]*im[j];prob+=p;let a=j&mask,parity=0;while(a){a&=a-1;parity^=1;}value+=(parity?-1:1)*p;
    }
    assert(Math.abs(prob-1)<1e-11,"normalization");return value;
  }
  const results=[];
  for(const ex of receipt.exports)for(const [variant,qasm] of Object.entries(ex.variants)){
    const actual=evaluate(qasm,ex.mask),expected=variant==="blind"?ex.blindExpected:ex.expected,absError=Math.abs(actual-expected);
    assert(absError<1e-10,"QASM replay");
    results.push({family:ex.family,pattern:ex.pattern,variant,expected,actual,absError});
  }
  return {programs:results.length,checks,maxError:Math.max(...results.map(x=>x.absError)),results};
}
const fs=require("node:fs");
const path=process.argv[2]||"research/TGR-QSIEVE-02/receipt.json";
console.log(JSON.stringify(checkQasm(JSON.parse(fs.readFileSync(path,"utf8"))),null,2));
