"use strict";
function experiment(){
  let checks=0;const check=(v,msg)=>{if(!v)throw Error(msg);checks++};
  const N=16,M=8;
  // Unnormalized DFT in Z[z]/(z^8+1), z=e^(-2 pi i/16).
  function exactDFT(x){
    return Array.from({length:N},(_,k)=>{
      const p=Array(M).fill(0);
      for(let t=0;t<N;t++){const j=(k*t)%N;p[j%M]+=(j<M?1:-1)*x[t];}
      return p;
    });
  }
  const support=x=>exactDFT(x).flatMap((p,k)=>p.some(v=>v!==0)?[k]:[]);
  const energy=x=>x.reduce((s,v)=>s+v*v,0);
  const read=x=>x.reduce((s,v,t)=>s+v*(t%2?-1:1),0)/N;
  const rows=[];
  for(let root=0;root<32;root++){
    const a=16+root,b=1+root%3,sign=root%2?-1:1;
    const high=Array.from({length:N},(_,t)=>a*[1,0,-1,0][(t+root)%4]);
    const low=Array.from({length:N},(_,t)=>sign*b*(t%2?-1:1));
    const x=high.map((v,t)=>v+low[t]),flip=high.map((v,t)=>v-low[t]);
    check(JSON.stringify(support(x))==="[4,8,12]","exact spectral support");
    check(JSON.stringify(support(high))==="[4,12]","ablation support");
    check(read(x)===sign*b&&read(high)===0&&read(low)===sign*b&&read(flip)===-sign*b,"causal mode test");
    rows.push({root,lowEnergyFraction:energy(low)/energy(x),full:read(x),highOnly:read(high),lowOnly:read(low),phaseFlip:read(flip)});
  }
  const DEN=1024,period=2*DEN,pi=Math.PI;
  const reduce=k=>((k+DEN)%period+period)%period-DEN;
  const Z=(mask,k)=>({type:"Z",mask,k}),H=q=>({type:"H",mask:1<<q});
  function fuse(gates){
    const out=[],terms=new Map();
    const flush=()=>{for(const [mask,k0] of terms){const k=reduce(k0);if(k)out.push(Z(mask,k));}terms.clear();};
    for(const g of gates){if(g.type==="Z")terms.set(g.mask,(terms.get(g.mask)||0)+g.k);else{flush();out.push(g);}}
    flush();return out;
  }
  // Exact rational sufficient error bound: pi < 22/7, triangle telescoping.
  function prune(gates,budgetNumerator,budgetDenominator){
    const candidates=gates.map((g,i)=>({g,i})).filter(x=>x.g.type==="Z").sort((a,b)=>Math.abs(a.g.k)-Math.abs(b.g.k)||a.i-b.i);
    let units=0;const drop=new Set();
    for(const {g,i} of candidates){
      const next=units+Math.abs(g.k);
      if(22*next*budgetDenominator<=budgetNumerator*7*DEN){units=next;drop.add(i);}
    }
    return {gates:gates.filter((g,i)=>!drop.has(i)),units,errorUpper:22*units/(7*DEN),removed:drop.size};
  }
  function pop(m){return (m&1)+((m>>1)&1)+((m>>2)&1);}
  function costs(gates){
    // Ideal all-to-all decomposed circuit: parity ladder, RZ, inverse ladder.
    const layers=[0,0,0];let one=0,two=0;
    function emit(qs){const l=1+Math.max(...qs.map(q=>layers[q]));for(const q of qs)layers[q]=l;if(qs.length===1)one++;else two++;}
    for(const g of gates){
      const qs=[0,1,2].filter(q=>g.mask&(1<<q));
      if(g.type==="H"){emit(qs);continue;}
      const target=qs[qs.length-1],controls=qs.slice(0,-1);
      for(const c of controls)emit([c,target]);emit([target]);for(const c of controls.reverse())emit([c,target]);
    }
    return {logicalTerms:gates.length,oneQ:one,twoQ:two,depth:Math.max(...layers)};
  }
  function run(gates,input){
    let r=input.r.slice(),i=input.i.slice();
    for(const g of gates){
      if(g.type==="H"){for(let j=0;j<8;j++)if(!(j&g.mask)){const k=j|g.mask;for(const v of [r,i]){const a=v[j],b=v[k];v[j]=(a+b)*Math.SQRT1_2;v[k]=(a-b)*Math.SQRT1_2;}}}
      else for(let j=0;j<8;j++){const a=pi*g.k/DEN*(pop(j&g.mask)%2?-1:1),c=Math.cos(a),s=Math.sin(a),x=r[j],y=i[j];r[j]=c*x-s*y;i[j]=s*x+c*y;}
    }return {r,i};
  }
  function dist(a,b){return Math.sqrt(a.r.reduce((s,v,j)=>s+(v-b.r[j])**2+(a.i[j]-b.i[j])**2,0));}
  const inputs=Array.from({length:8},(_,j)=>({r:Array.from({length:8},(_,k)=>+(k===j)),i:Array(8).fill(0)}));
  inputs.push({r:Array(8).fill(1/Math.sqrt(8)),i:Array(8).fill(0)});
  inputs.push({r:Array.from({length:8},(_,j)=>j%2?0:.5),i:Array.from({length:8},(_,j)=>j%2?.5:0)});
  const cases=[];
  for(let root=0;root<16;root++)for(const kind of ["constructed_cancellation","large_noncommuting_control"]){
    const base=[];
    for(let block=0;block<6;block++){
      if(kind==="constructed_cancellation"){
        const k=90+root+block;
        base.push(Z(3,k),Z(6,-2*k),Z(1,100),Z(3,-k),Z(6,2*k),Z(5,1),Z(7,-1),Z(1,-100),Z(2,128+root));
      }else{
        base.push(Z(3,90+root),H(0),Z(3,-90-root),Z(6,100+block),H(1),Z(6,-100-block),Z(7,128),H(2));
      }
      base.push(H(block%3));
    }
    const exact=fuse(base),approx=prune(exact,1,25);let maxExact=0,maxApprox=0;
    for(const x of inputs){
      const y=run(base,x),z=run(exact,x),w=run(approx.gates,x);
      maxExact=Math.max(maxExact,dist(y,z));maxApprox=Math.max(maxApprox,dist(y,w));
    }
    check(maxExact<1e-12,"exact fusion statevector replay");
    check(maxApprox<=approx.errorUpper+1e-12&&approx.errorUpper<=.04,"approximation bound");
    const bc=costs(base),ec=costs(exact),ac=costs(approx.gates);
    if(kind==="large_noncommuting_control")check(bc.depth===ec.depth&&ec.depth===ac.depth&&approx.removed===0,"negative control retained");
    cases.push({root,kind,base:bc,exact:ec,approx:ac,errorUpper:approx.errorUpper,maxExact,maxApprox,removed:approx.removed});
  }
  const fixture=[Z(1,256),H(0),Z(1,-256)];
  const illegal=[H(0)];
  check(dist(run(fixture,inputs[0]),run(illegal,inputs[0]))>.1,"cross-barrier cancellation fails");
  const mean=(a,f)=>a.reduce((s,x)=>s+f(x),0)/a.length;
  const summary={spectral:{minLowEnergy:Math.min(...rows.map(x=>x.lowEnergyFraction)),maxLowEnergy:Math.max(...rows.map(x=>x.lowEnergyFraction)),meanLowEnergy:mean(rows,x=>x.lowEnergyFraction)},circuits:{}};
  for(const kind of ["constructed_cancellation","large_noncommuting_control"]){
    const a=cases.filter(x=>x.kind===kind);
    summary.circuits[kind]={baseDepth:mean(a,x=>x.base.depth),exactDepth:mean(a,x=>x.exact.depth),approxDepth:mean(a,x=>x.approx.depth),base2Q:mean(a,x=>x.base.twoQ),exact2Q:mean(a,x=>x.exact.twoQ),approx2Q:mean(a,x=>x.approx.twoQ),maxError:Math.max(...a.map(x=>x.maxApprox)),bound:Math.max(...a.map(x=>x.errorUpper))};
  }
  return {experiment:"TGR-FOURIER-SIEVE-01",checks,summary,rows,cases};
}
console.log(JSON.stringify(experiment(),null,2));
