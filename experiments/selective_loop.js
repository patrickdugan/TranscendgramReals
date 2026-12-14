"use strict";
function selective(core){
  const {train,make,forward,prepare,P,H,ROOTS,sign,dot}=core;
  const CAL=4096,TEST=2048,RISK=.01,alpha=.05,thresholds=[0,.1,.2,.3,.4,.5,.6,.75,1],types=["linear","linear_ar2","linear_phase"];
  const perAlpha=alpha/(2*ROOTS*thresholds.length*types.length),logAlpha=Math.log(perAlpha);
  let checks=0;const check=(b,m)=>{if(!b)throw Error(m);checks++};
  function logAdd(a,b){if(a===-Infinity)return b;if(b===-Infinity)return a;const m=Math.max(a,b);return m+Math.log1p(Math.exp(Math.min(a,b)-m));}
  function logCDF(n,k,p){
    if(k>=n||p===0)return 0;if(p===1)return -Infinity;
    let z=n*Math.log1p(-p),s=z,odds=Math.log(p)-Math.log1p(-p);
    for(let j=1;j<=k;j++){z+=Math.log(n-j+1)-Math.log(j)+odds;s=logAdd(s,z);}
    return Math.min(0,s);
  }
  function upper(n,k){
    if(!n||k===n)return 1;let lo=k/n,hi=1;
    for(let j=0;j<54;j++){const m=(lo+hi)/2;if(logCDF(n,k,m)>logAlpha)lo=m;else hi=m;}
    return hi;
  }
  check(Math.abs(upper(1000,0)-(1-Math.exp(logAlpha/1000)))<1e-13,"zero error exact special case");
  const rules=types.flatMap(type=>thresholds.map(threshold=>({type,threshold})));
  function predict(p,c,x){
    const f=forward(p,x,P),y=f.y.map(v=>v[0]);
    const linear=dot(c.rows[P],f.h[P]);
    let prev=y[P-1],last=y[P];
    for(let j=1;j<=P;j++){const a=c.ar[0]+c.ar[1]*last+c.ar[2]*prev;prev=last;last=a;}
    const b=[1,Math.cos(c.best.omega*2*P),Math.sin(c.best.omega*2*P)],a=c.best.proj.map(row=>dot(row,y));
    return {linear,ar2:last,phase:dot(b,a)};
  }
  function accept(z,r){return Math.abs(z.linear)>=r.threshold&&(r.type==="linear"||sign(z.linear)===sign(r.type==="linear_ar2"?z.ar2:z.phase));}
  function table(p,c,data,shift=1){
    return data.map(s=>{
      const x=s.x.map(v=>v*shift),z=predict(p,c,x),actual=forward(p,x,2*P).y[2*P][0];
      return {z,wrong:sign(z.linear)!==sign(actual)};
    });
  }
  function metrics(a,r){
    let n=0,k=0;
    for(const x of a)if(r&&accept(x.z,r)){n++;k+=+x.wrong;}
    return {accepted:n,errors:k,coverage:n/a.length,conditionalError:n?k/n:null,overallError:k/a.length,skippedFutureLoops:n*P,meanLoops:2*P-P*n/a.length};
  }
  const cases=[];
  for(const kind of ["periodic","detuned"])for(let i=0;i<ROOTS;i++){
    const seed=81000+i+(kind==="detuned"?100:0),p=train(seed,kind),c=prepare(p,make(seed+20000,48,kind));
    const cal=table(p,c,make(seed+50000,CAL,kind));
    const candidates=rules.map(r=>{
      const m=metrics(cal,r),n=m.accepted,k=m.errors,valid=n>0&&logCDF(n,k,RISK)<logAlpha-1e-9;
      return {rule:r,...m,valid,upper:upper(n,k)};
    });
    for(const v of candidates)if(v.valid)check(v.upper<=RISK,"calibration bound");
    const selected=candidates.filter(x=>x.valid).sort((a,b)=>b.accepted-a.accepted||a.upper-b.upper)[0]??null;
    const test=table(p,c,make(seed+60000,TEST,kind)),shift=table(p,c,make(seed+70000,TEST,kind),1.6),r=selected?.rule??null;
    const normal=metrics(test,r),shifted=metrics(shift,r),unguarded=metrics(test,rules[0]),shiftUnguarded=metrics(shift,rules[0]);
    check(normal.skippedFutureLoops===P*normal.accepted&&normal.errors<=normal.accepted,"accounting");
    cases.push({kind,seed,selected,normal,shifted,unguarded,shiftUnguarded,candidates});
  }
  const summary={};
  for(const kind of ["periodic","detuned"]){
    const a=cases.filter(x=>x.kind===kind),sum=(f)=>a.reduce((s,x)=>s+f(x),0);
    function combine(key){const n=sum(x=>x[key].accepted),k=sum(x=>x[key].errors);return {accepted:n,errors:k,coverage:n/(TEST*a.length),conditionalError:n?k/n:null,overallError:k/(TEST*a.length),meanLoops:sum(x=>x[key].meanLoops)/a.length,skippedFutureLoops:sum(x=>x[key].skippedFutureLoops)};}
    summary[kind]={selected:a.map(x=>x.selected?{rule:x.selected.rule,coverage:x.selected.coverage,upper:x.selected.upper,errors:x.selected.errors}:null),normal:combine("normal"),shifted:combine("shifted"),unguarded:combine("unguarded"),shiftUnguarded:combine("shiftUnguarded")};
  }
  return {experiment:"TGR-FOURIER-LOOP-03",calibrationPerModel:CAL,testPerModel:TEST,shift:1.6,targetConditionalRisk:RISK,familywiseAlpha:alpha,perRuleAlpha:perAlpha,checks,summary,cases};
}
const {experiment}=require("./offgrid_loop.js");
console.log(JSON.stringify(selective(experiment("helpers")),null,2));
