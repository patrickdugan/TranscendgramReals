"use strict";
function study(examples){
  "use strict";
  let checks=0; const check=(b,msg)=>{if(!b)throw Error(msg);checks++};
  const N=8,id="01234567",gates=[];
  for(let t=0;t<3;t++){
    const other=[0,1,2].filter(q=>q!==t);
    gates.push({kind:"x",t,c:[],w:1});
    for(const c of other)gates.push({kind:"cx",t,c:[c],w:1001});
    gates.push({kind:"ccx",t,c:other,w:6015});
  }
  const compose=(a,b)=>Array.from(a,x=>b[Number(x)]).join("");
  for(const g of gates)g.perm=Array.from({length:N},(_,i)=>g.c.every(c=>i&(1<<c))?i^(1<<g.t):i).join("");
  function power(p,k){let out=id;while(k){if(k%2)out=compose(out,p);k=Math.floor(k/2);if(k)p=compose(p,p);}return out;}
  function order(p){let r=p,k=1;while(r!==id){r=compose(r,p);k++;}return k;}
  function heapPush(a,x){let i=a.length;a.push(x);while(i){const p=(i-1)>>1;if(a[p][0]<=x[0])break;a[i]=a[p];i=p;}a[i]=x;}
  function heapPop(a){const out=a[0],x=a.pop();if(a.length){let i=0;while(2*i+1<a.length){let j=2*i+1;if(j+1<a.length&&a[j+1][0]<a[j][0])j++;if(a[j][0]>=x[0])break;a[i]=a[j];i=j;}a[i]=x;}return out;}
  const dist=new Map([[id,0]]),prev=new Map(),heap=[[0,id]];
  while(heap.length){
    const [d,p]=heapPop(heap);if(d!==dist.get(p))continue;
    for(let j=0;j<gates.length;j++){
      const g=gates[j],q=compose(p,g.perm),v=d+g.w;
      if(v<(dist.get(q)??Infinity)){dist.set(q,v);prev.set(q,[p,j]);heapPush(heap,[v,q]);}
    }
  }
  check(dist.size===40320,"all permutations");
  // Verify distance labels independently of heap traversal: all edge inequalities and predecessor paths.
  for(const [p,d] of dist){
    if(p!==id){const [q,j]=prev.get(p);check(compose(q,gates[j].perm)===p&&dist.get(q)+gates[j].w===d,"predecessor equality");}
    for(const g of gates)check(dist.get(compose(p,g.perm))<=d+g.w,"distance potential");
  }
  function synth(p){const out=[];while(p!==id){const [q,j]=prev.get(p);out.push(j);p=q;}return out.reverse();}
  function sequence(s){let p=id;for(const j of s)p=compose(p,gates[j].perm);return p;}
  function cancel(s){const a=[];for(const j of s){if(a.at(-1)===j)a.pop();else a.push(j);}return a;}
  function repeat(s,k){return cancel(Array.from({length:k},()=>s).flat());}
  function cost(s){
    let one=0,two=0,ccx=0;const layers=[0,0,0];
    function emit(q){const t=1+Math.max(...q.map(i=>layers[i]));for(const i of q)layers[i]=t;if(q.length===1)one++;else two++;}
    for(const j of s){const g=gates[j],t=g.t;if(g.kind==="x")emit([t]);else if(g.kind==="cx")emit([g.c[0],t]);else{
      const [a,b]=g.c;ccx++;
      // Standard exact CCX decomposition: Ht, CXbt,Tdg t,CXat,Tt,CXbt,Tdg t,CXat,Tb,Tt,Ht,CXab,Ta,Tdg b,CXab.
      for(const q of [[t],[b,t],[t],[a,t],[t],[b,t],[t],[a,t],[b],[t],[t],[a,b],[a],[b],[a,b]])emit(q);
    }}
    return {logical:s.length,one,two,ccx,depth:Math.max(...layers),weighted:1000*two+one+two};
  }
  function qasm(s){
    return ["OPENQASM 2.0;",'include "qelib1.inc";',"qreg q[3];",...s.map(j=>{const g=gates[j];return `${g.kind} ${[...g.c,g.t].map(q=>`q[${q}]`).join(",")};`})].join("\n")+"\n";
  }
  // Independent numerical check of primitive Toffoli decomposition on all basis states.
  function ccxDecomp(a,b,t){
    return [["h",t],["cx",b,t],["tdg",t],["cx",a,t],["t",t],["cx",b,t],["tdg",t],["cx",a,t],["t",b],["t",t],["h",t],["cx",a,b],["t",a],["tdg",b],["cx",a,b]];
  }
  let maxDecompError=0;
  for(const g of gates.filter(g=>g.kind==="ccx"))for(let start=0;start<N;start++){
    let r=Array(N).fill(0),im=r.slice();r[start]=1;
    for(const [op,a,b] of ccxDecomp(...g.c,g.t)){
      if(op==="h"){for(let i=0;i<N;i++)if(!(i&(1<<a))){const j=i|(1<<a);for(const x of [r,im]){const u=x[i],v=x[j];x[i]=(u+v)*Math.SQRT1_2;x[j]=(u-v)*Math.SQRT1_2;}}}
      else if(op==="cx"){for(let i=0;i<N;i++)if((i&(1<<a))&&!(i&(1<<b))){const j=i|(1<<b);[r[i],r[j]]=[r[j],r[i]];[im[i],im[j]]=[im[j],im[i]];}}
      else {const phase=(op==="t"?1:-1)*Math.PI/4,c=Math.cos(phase),s=Math.sin(phase);for(let i=0;i<N;i++)if(i&(1<<a)){const x=r[i],y=im[i];r[i]=x*c-y*s;im[i]=x*s+y*c;}}
    }
    const target=Number(g.perm[start]),err=Math.sqrt(r.reduce((v,x,i)=>v+(x-Number(i===target))**2+im[i]**2,0));maxDecompError=Math.max(maxDecompError,err);check(err<1e-12,"coherent Toffoli decomposition");
  }
  const samples=examples.map(a=>({kind:"learned",p:a.join("")}));
  let seed=0x18b782c9;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
  const seen=new Set(samples.map(x=>x.p));
  while(samples.filter(x=>x.kind==="generic").length<64){
    const p=Array.from(id);for(let j=N-1;j>0;j--){const k=Math.floor(rng()*(j+1));[p[j],p[k]]=[p[k],p[j]];}
    const s=p.join("");if(seen.has(s))continue;seen.add(s);samples.push({kind:"generic",p:s});
  }
  const horizons=[1,2,4,8,16,32],cases=[],exports=[];
  for(const {kind,p} of samples){
    const base=synth(p),ord=order(p);check(sequence(base)===p&&cost(base).weighted===dist.get(p),"base optimal");
    for(const k of horizons){
      const target=power(p,k),r=k%ord,naive=repeat(base,k),a=repeat(base,r),b=repeat(base.slice().reverse(),(ord-r)%ord);
      const periodic=cost(a).weighted<=cost(b).weighted?a:b,direct=synth(target);
      for(const s of [naive,periodic,direct])check(sequence(s)===target,"exact permutation equality");
      const nc=cost(naive),pc=cost(periodic),dc=cost(direct);
      check(dc.weighted===dist.get(target)&&dc.weighted<=pc.weighted&&dc.weighted<=nc.weighted,"optimal power");
      cases.push({kind,p,k,order:ord,naive:nc,periodic:pc,direct:dc});
      if(kind==="learned"&&exports.length<8&&k>=4&&target!==id&&dc.two<pc.two)exports.push({p,k,target,programs:{repeated:qasm(naive),period_reduced:qasm(periodic),direct:qasm(direct)}});
    }
  }
  const summary={};for(const kind of ["learned","generic"])for(const k of horizons){
    const a=cases.filter(x=>x.kind===kind&&x.k===k),mean=(f)=>a.reduce((s,x)=>s+f(x),0)/a.length;
    summary[kind+"/"+k]={records:a.length,means:Object.fromEntries(["naive","periodic","direct"].map(t=>[t,{two:mean(x=>x[t].two),depth:mean(x=>x[t].depth),weighted:mean(x=>x[t].weighted)}])),strictTwoQWinsVsPeriodic:a.filter(x=>x.direct.two<x.periodic.two).length,depthRegressionsVsPeriodic:a.filter(x=>x.direct.depth>x.periodic.depth).length};
  }
  return {experiment:"TGR-QPOWER-01",checks,maxDecompError,states:dist.size,weightedGateFamily:"positive X/CX/CCX, weights 1/1001/6015",summary,cases,exports};
}
const fs=require("node:fs");
const summary=JSON.parse(fs.readFileSync(process.argv[2]||"research/TGR-CONTEXT-OPERATOR-02/summary.json","utf8"));
console.log(JSON.stringify(study(summary.families.perm.examples.flat()),null,2));
