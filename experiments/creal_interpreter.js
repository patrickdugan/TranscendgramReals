"use strict";
function experiment(){
  "use strict";
  let checks=0;
  function check(v,m){if(!v)throw Error(m);checks++;}
  const range=n=>Array.from({length:n},(_,i)=>i);
  function arithmetic(bits){
    const D=1n<<BigInt(bits);
    function floor(n,d){if(d<=0n)throw Error("positive divisor required");const q=n/d,r=n%d;return r<0n?q-1n:q;}
    const ceil=(n,d)=>-floor(-n,d);
    const lo=(a,b)=>a<b?a:b,hi=(a,b)=>a>b?a:b;
    const rat=(n,d=1)=>{n=BigInt(n);d=BigInt(d);return [floor(n*D,d),ceil(n*D,d)]};
    const add=(a,b)=>[a[0]+b[0],a[1]+b[1]],sub=(a,b)=>[a[0]-b[1],a[1]-b[0]];
    const mul=(a,b)=>{
      const t=[a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]];
      return [floor(t.reduce(lo),D),ceil(t.reduce(hi),D)];
    };
    function div(a,b){
      if(b[0]<=0n)throw Error("denominator not positive");
      const ns=[a[0],a[1]],ds=[b[0],b[1]],l=[],u=[];
      for(const n of ns)for(const d of ds){l.push(floor(n*D,d));u.push(ceil(n*D,d));}
      return [l.reduce(lo),u.reduce(hi)];
    }
    const relu=a=>[hi(a[0],0n),hi(a[1],0n)];
    const clip=a=>[lo(hi(a[0],0n),D),lo(hi(a[1],0n),D)];
    const inside=(a,b)=>a[0]>=b[0]&&a[1]<=b[1];
    let expCalls=0;
    function expPoint(x){
      if(x< -4n*D||x>4n*D)throw Error("exp domain exceeded");
      expCalls++;
      if(x<0n)return div(rat(1),expPositive(-x));
      return expPositive(x);
    }
    function expPositive(x){
      // 0 <= x/D <= 4; reduce argument by 8 to <= 1/2.
      const r=[floor(x,8n),ceil(x,8n)];
      let term=rat(1),sum=term;
      for(let j=1;j<=16;j++){term=div(mul(term,r),rat(j));sum=add(sum,term);}
      const next=div(mul(term,r),rat(17));
      // All positive terms; remaining exact tail <= 2 times term 17.
      let e=[sum[0],sum[1]+2n*next[1]];
      for(let j=0;j<3;j++)e=mul(e,e);
      return e;
    }
    function exp(a){return [expPoint(a[0])[0],expPoint(a[1])[1]];}
    // Normalized two-token attention with scalar values +1 and -1.
    // Computing one weight via the ratio form preserves the common denominator.
    function contrast(u){
      const p=div(rat(1),add(rat(1),exp(mul(rat(-2),u))));
      return sub(mul(rat(2),clip(p)),rat(1));
    }
    function box(l,u,d=1){return [rat(l,d)[0],rat(u,d)[1]];}
    return {D,rat,box,add,sub,mul,div,relu,clip,inside,exp,contrast,expCalls:()=>expCalls};
  }
  function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(1664525,x)+1013904223)>>>0;return x/4294967296;};}
  const WD=1024,UD=256;
  function fit(L,seed){
    const r=rng(seed),order=range(L);
    for(let i=L-1;i>0;i--){const j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]];}
    const truth=range(L);for(let i=0;i<L;i++)truth[order[i]]=order[(i+1)%L];
    const w=range(L).map(()=>range(L).map(()=>.12*(2*r()-1)));
    // SGD on preactivation targets with jittered continuous phase codes.
    // The fixed attention branch is part of the forward computation.
    let last=0;
    for(let step=0;step<320;step++){
      const grad=range(L).map(()=>range(L).fill(0));let loss=0;
      for(let p=0;p<L;p++)for(let n=0;n<3;n++){
        const s=range(L).map(i=>(i===p?7/8:0)+r()/8),u=2*r()-1,d=(Math.tanh(u)-Math.tanh(u+1/32))/2;
        for(let i=0;i<L;i++){
          const v=w[i].reduce((a,b,j)=>a+b*s[j],0)-.5+d,target=i===truth[p]?1.5:-.5,e=v-target;
          loss+=e*e;
          for(let j=0;j<L;j++)grad[i][j]+=e*s[j]/(3*L);
        }
      }
      last=loss/(3*L*L);
      for(let i=0;i<L;i++)for(let j=0;j<L;j++)w[i][j]-=.9*grad[i][j];
    }
    const weights=w.map(row=>row.map(v=>Math.round(v*WD)));
    // Proposal comes from the quantized network's canonical point outputs,
    // not from the teacher permutation.
    const proposed=range(L).map(p=>{
      const z=weights.map(row=>row[p]/WD-.5-Math.tanh(1/32)/2);
      return range(L).sort((a,b)=>z[b]-z[a]||a-b)[0];
    });
    check(new Set(proposed).size===L,"learned phase map must be bijective");
    return {L,seed,weights,proposed,teacherForAudit:truth,trainLoss:last};
  }
  function phaseBox(A,L,p){
    return range(L).map(i=>i===p?A.box(7,8,8):A.box(0,1,8));
  }
  function canonical(A,L,p){return range(L).map(i=>A.rat(Number(i===p)));}
  function forward(A,model,s,u,mode="raw",fault=false,eta=A.box(-1,1,8)){
    const {rat,box,add,sub,mul,clip}=A;
    const a=A.contrast(u);
    // For a(x)=2 sigmoid(2x)-1=tanh(x), 0<=a'(x)<=1.
    // Thus (a(u)-a(u+1/32))/2 lies in [-1/64,0].
    const d=mode==="coupled"?box(-1,0,64):mul(rat(1,2),sub(a,A.contrast(add(u,rat(1,32)))));
    let v=model.weights.map(row=>add(row.reduce((z,w,j)=>add(z,mul(rat(w,WD),s[j])),rat(-1,2)),d));
    if(fault){
      const g=clip(sub(mul(rat(4),u),rat(3))),h=sub(rat(1),g);
      v=v.map((x,i)=>add(mul(h,x),mul(g,v[(i+v.length-1)%v.length])));
    }
    const next=v.map(clip),nu=add(add(mul(rat(1,2),u),mul(rat(1,4),a)),eta);
    return {s:next,u:nu};
  }
  function contained(A,model,p,out){
    const targets=phaseBox(A,model.L,p);
    return out.s.every((x,i)=>A.inside(x,targets[i]))&&A.inside(out.u,A.box(-1,1));
  }
  function evalBox(A,m,p,l,r,mode="raw",fault=false){
    return contained(A,m,m.proposed[p],forward(A,m,phaseBox(A,m.L,p),A.box(l,r,UD),mode,fault));
  }
  function certify(m,p,bits,kind,depthCap=8){
    const A=arithmetic(bits);let evaluations=0;const leaves=[];
    function ok(l,r){evaluations++;return evalBox(A,m,p,l,r,kind==="coupled"?"coupled":"raw");}
    if(kind==="uniform"){
      for(let d=0;d<=depthCap;d++){
        const n=2**d,step=2*UD/n,yes=[];
        for(let i=0;i<n;i++){const l=-UD+i*step,r=l+step;if(ok(l,r))yes.push([l,r]);}
        if(yes.length===n)return {status:"PASS",bits,kind,depth:d,evaluations,expCalls:A.expCalls(),leaves:yes};
      }
      return {status:"UNKNOWN",bits,kind,evaluations,expCalls:A.expCalls(),leaves:[]};
    }
    let maxDepth=0;
    function visit(l,r,d){
      maxDepth=Math.max(maxDepth,d);
      if(ok(l,r)){leaves.push([l,r]);return true;}
      if(d===depthCap||r-l<=1||kind==="coupled")return false;
      const mid=(l+r)/2;
      const a=visit(l,mid,d+1),b=visit(mid,r,d+1);
      return a&&b;
    }
    const pass=visit(-UD,UD,0);
    return {status:pass?"PASS":"UNKNOWN",bits,kind,depth:maxDepth,evaluations,expCalls:A.expCalls(),leaves:pass?leaves:[]};
  }
  function verify(m,p,c){
    if(c.status!=="PASS"||!c.leaves.length)return false;
    const A=arithmetic(40);
    if(c.leaves[0][0]!==-UD||c.leaves.at(-1)[1]!==UD)return false;
    for(let i=0;i<c.leaves.length;i++){
      const [l,r]=c.leaves[i];
      if(!Number.isInteger(l)||!Number.isInteger(r)||l>=r||(i&&l!==c.leaves[i-1][1]))return false;
      if(!evalBox(A,m,p,l,r,c.kind==="coupled"?"coupled":"raw"))return false;
    }
    return true;
  }
  // Exact signed rounding, interval inclusion, exponential sanity diagnostics.
  for(const bits of [8,12,20,32,40]){
    const A=arithmetic(bits),D=Number(A.D),real=x=>x.map(v=>Number(v)/D);
    for(const n of [-7,-1,0,1,7])for(const d of [3,5,8]){
      const x=real(A.rat(n,d));check(x[0]<=n/d&&n/d<=x[1],"signed rounding");
      for(const b of [-3,1,4]){
        const z=real(A.mul(A.rat(n,d),A.rat(b,7))),v=n*b/(d*7);
        check(z[0]<=v&&v<=z[1],"signed multiply");
      }
    }
    for(let i=-64;i<=64;i++){
      const t=i/16,a=real(A.exp(A.rat(i,16))),e=Math.exp(t);
      check(a[0]<=e+1e-13&&e<=a[1]+1e-13,"exp diagnostic");
    }
    for(let i=-32;i<=32;i++){
      const t=i/32,a=real(A.contrast(A.rat(i,32))),e=Math.tanh(t);
      check(a[0]<=e+1e-13&&e<=a[1]+1e-13,"attention diagnostic");
    }
  }
  const cases=[];
  for(const L of [5,7,11,13])for(let root=0;root<2;root++){
    const m=fit(L,20261215+100*L+root),A=arithmetic(40),phases=[],faultWitnesses=[];
    check(m.proposed.every((v,i)=>v===m.teacherForAudit[i]),"point learning audit");
    for(let p=0;p<L;p++){
      const coarse=evalBox(arithmetic(24),m,p,-UD,UD);
      const lowPrecision=certify(m,p,8,"adaptive",6),medium=certify(m,p,12,"adaptive",6),adaptive=certify(m,p,24,"adaptive",6),uniform=certify(m,p,24,"uniform",6),coupled=certify(m,p,24,"coupled",0);
      for(const c of [lowPrecision,medium,adaptive,uniform,coupled])if(c.status==="PASS")check(verify(m,p,c),"independent high precision cover replay");
      check(adaptive.status==="PASS"&&uniform.status==="PASS"&&coupled.status==="PASS","safe invariant boxes");
      // A malformed cover may not qualify even if all retained leaves are valid.
      const broken={...adaptive,leaves:adaptive.leaves.slice(1)};
      check(!verify(m,p,broken),"missing leaf rejected");
      const s=canonical(A,L,p),good=forward(A,m,s,A.rat(0),"raw",true,A.rat(0)),bad=forward(A,m,s,A.rat(1),"raw",true,A.rat(0)),target=m.proposed[p],alternate=(target+1)%L;
      check(contained(A,m,target,good)&&contained(A,m,alternate,bad)&&!contained(A,m,target,bad),"exact interval cross-phase witness");
      faultWitnesses.push({p,u0Class:target,u1Class:alternate});
      phases.push({p,target,coarse,lowPrecision,medium,adaptive,uniform,coupled});
    }
    // Every certified box maps into the next box for ALL nuisance and eta values.
    // Induction plus cycle arithmetic yields a proof of arbitrary horizon readout.
    const horizons=[0n,1n,2n,4n,8n,16n,32n,1000000000000n],long=[];
    function power(p,k){let x=p;const j=Number(k%BigInt(L));for(let i=0;i<j;i++)x=m.proposed[x];return x;}
    for(let p=0;p<L;p++){
      let x=p;for(let j=0;j<L;j++){x=m.proposed[x];check(j===L-1?x===p:x!==p,"cycle length");}
      for(const k of horizons){const dest=power(p,k);let independent=p;for(let j=0;j<Number(k%BigInt(L));j++)independent=m.teacherForAudit[independent];check(dest===independent,"long horizon index audit");long.push({p,k:k.toString(),dest,observable:Number(dest===0)});}
    }
    cases.push({model:m,phases,faultWitnesses,long});
  }
  const all=cases.flatMap(c=>c.phases),summary={models:cases.length,phaseBoxes:all.length,coarsePass:all.filter(x=>x.coarse).length,modes:{}};
  for(const k of ["lowPrecision","medium","adaptive","uniform","coupled"]){
    const a=all.map(x=>x[k]),b=a.filter(x=>x.status==="PASS");
    summary.modes[k]={passed:b.length,unknown:a.length-b.length,evaluations:a.reduce((s,x)=>s+x.evaluations,0),expCalls:a.reduce((s,x)=>s+x.expCalls,0),leafCount:b.reduce((s,x)=>s+x.leaves.length,0),maxDepth:Math.max(...b.map(x=>x.depth))};
  }
  summary.faultWitnesses=cases.reduce((s,x)=>s+x.faultWitnesses.length,0);
  summary.horizonChecks=cases.reduce((s,x)=>s+x.long.length,0);
  return {experiment:"TGR-CREAL-INTERPRETER-01",weightDenominator:WD,partitionDenominator:UD,checks,summary,cases};
}
console.log(JSON.stringify(experiment(),null,2));
