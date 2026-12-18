"use strict";
function verifyReceipt(receipt){
  "use strict";
  let checks=0;
  const check=(v,m)=>{if(!v)throw Error(m);checks++;};
  const D=1024n, S=8n*D;
  const range=n=>Array.from({length:n},(_,i)=>i);
  const clip=x=>x<0n?0n:x>S?S:x;
  function validate(m){
    const L=m.L,g=m.proposed,W=m.weights;
    if(!Number.isSafeInteger(L)||L<2||L>64||!Array.isArray(g)||g.length!==L||!Array.isArray(W)||W.length!==L)return null;
    if(g.some(x=>!Number.isSafeInteger(x)||x<0||x>=L)||new Set(g).size!==L)return null;
    if(W.some(r=>!Array.isArray(r)||r.length!==L||r.some(w=>!Number.isSafeInteger(w)||Math.abs(w)>65536)))return null;
    let minimumSlack=S;const margins=[];
    for(let p=0;p<L;p++){
      let slack=S;
      for(let i=0;i<L;i++){
        // Common denominator S=8*1024. Use the exact coupled contrast bound:
        // -1/64 <= (tanh(u)-tanh(u+1/32))/2 <= 0.
        let l=-S/2n-S/64n,h=-S/2n;
        for(let j=0;j<L;j++){
          const w=BigInt(W[i][j]),a=BigInt(j===p?7:0),b=BigInt(j===p?8:1);
          l+=w*(w>=0n?a:b);h+=w*(w>=0n?b:a);
        }
        l=clip(l);h=clip(h);
        const t=g[p],lower=i===t?7n*S/8n:0n,upper=i===t?S:S/8n;
        if(l<lower||h>upper)return null;
        // Ignore slack at the global saturation boundaries.
        const s=i===t?l-lower:upper-h;
        if(s<slack)slack=s;
      }
      margins.push(Number(slack));
      if(slack<minimumSlack)minimumSlack=slack;
    }
    // Nuisance update: |u/2 + tanh(u)/4 + eta| <= 7/8.
    return {L,permutation:g.slice(),marginDenominator:Number(S),minimumPhaseSlack:Number(minimumSlack),perPhaseSlack:margins,nuisanceRadiusNumerator:7,nuisanceRadiusDenominator:8};
  }
  function route(cert,s,u,den,horizon,marker=0){
    if(!cert||typeof den!=="bigint"||den<=0n||typeof horizon!=="bigint"||horizon<0n||!Number.isInteger(marker)||marker<0||marker>=cert.L||s.length!==cert.L||typeof u!=="bigint"||s.some(x=>typeof x!=="bigint"))return {status:"UNKNOWN"};
    if(u< -den||u>den)return {status:"UNKNOWN"};
    let p=-1;
    for(let i=0;i<cert.L;i++){
      if(s[i]<0n||s[i]>den)return {status:"UNKNOWN"};
      if(8n*s[i]>=7n*den){if(p!==-1)return {status:"UNKNOWN"};p=i;}
      else if(8n*s[i]>den)return {status:"UNKNOWN"};
    }
    if(p<0)return {status:"UNKNOWN"};
    let z=cert.permutation[p],order=1;
    while(z!==p){if(order>=cert.L)throw Error("invalid cycle");z=cert.permutation[z];order++;}
    let j=Number(horizon%BigInt(order));z=p;while(j--)z=cert.permutation[z];
    return {status:"CERTIFIED_IDEAL_REAL_MAP",phase:z,observable:Number(z===marker),cycleLength:order};
  }
  check(receipt.weightDenominator===Number(D)&&receipt.experiment==="TGR-CREAL-INTERPRETER-01","schema");
  const models=[];
  for(const c of receipt.cases){
    const m=c.model,a=validate(m);check(a!==null,"independent exact affine proof");
    const wrong={...m,proposed:m.proposed.map(x=>(x+1)%m.L)};
    check(validate(wrong)===null,"altered permutation rejected");
    const zero={...m,weights:m.weights.map(row=>row.map(()=>0))};
    check(validate(zero)===null,"zero weight substitution rejected");
    const malformed={...m,weights:m.weights.map((row,i)=>row.map((v,j)=>i===0&&j===0?v+.5:v))};
    check(validate(malformed)===null,"noninteger weight rejected");
    let routed=0;
    for(let p=0;p<m.L;p++){
      for(const high of [7n,8n])for(const low of [0n,1n])for(const u of [-8n,0n,8n]){
        const x=range(m.L).map(i=>i===p?high:low);
        for(const k of [0n,1n,2n,32n,1000000000000n,10n**30n]){
          const v=route(a,x,u,8n,k);
          let dest=p;
          // Independent binary powering of the finite permutation.
          let t=k,f=m.proposed.slice();
          while(t){if(t&1n)dest=f[dest];t>>=1n;if(t)f=f.map(i=>f[i]);}
          check(v.status==="CERTIFIED_IDEAL_REAL_MAP"&&v.phase===dest&&v.observable===Number(dest===0),"lazy exact endpoint");
          routed++;
        }
      }
      const ambiguous=range(m.L).map(i=>i===p?6n:0n);
      check(route(a,ambiguous,0n,8n,1n).status==="UNKNOWN","out-of-domain phase");
      const canonical=range(m.L).map(i=>i===p?8n:0n);
      check(route(a,canonical,9n,8n,1n).status==="UNKNOWN","out-of-domain nuisance");
    }
    models.push({seed:m.seed,...a,routed});
  }
  return {experiment:"TGR-CREAL-INTERPRETER-01-INDEPENDENT",checks,models,phaseBoxes:models.reduce((s,m)=>s+m.L,0),routed:models.reduce((s,m)=>s+m.routed,0),minimumPhaseSlackNumerator:Math.min(...models.map(m=>m.minimumPhaseSlack)),denominator:Number(S)};
}
const fs=require("node:fs");
const path=process.argv[2]||"research/TGR-CREAL-INTERPRETER-01/receipt.json";
console.log(JSON.stringify(verifyReceipt(JSON.parse(fs.readFileSync(path,"utf8"))),null,2));
