"use strict";
function experiment(){
  const n=5,N=1<<n,D=1024,limit=64;
  let checks=0;const check=(b,m)=>{if(!b)throw Error(m);checks++};
  const pc=m=>{let k=0;for(;m;m&=m-1)k++;return k};
  const key=(x,z)=>x*N+z, xx=p=>Math.floor(p/N),zz=p=>p%N;
  const anti=(p,q)=>(pc(xx(p)&zz(q))+pc(zz(p)&xx(q)))%2;
  const H=q=>({h:q}),Z=(mask,k)=>({mask,k});
  const mod=(x,m)=>(x%m+m)%m,reduce=k=>mod(k+D,2*D)-D;
  function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296;}}
  function fuse(gs){
    const out=[],m=new Map();
    function flush(){for(const [mask,k0] of m){const k=reduce(k0);if(k)out.push(Z(mask,k));}m.clear();}
    for(const g of gs){if(g.h===undefined)m.set(g.mask,(m.get(g.mask)||0)+g.k);else{flush();if(out.at(-1)?.h===g.h)out.pop();else out.push(g);}}
    flush();return out;
  }
  function cone(gs,obs){
    let support=obs.reduce((m,p)=>m|xx(p)|zz(p),0);const kept=[];
    for(let i=gs.length-1;i>=0;i--){const g=gs[i],m=g.h===undefined?g.mask:1<<g.h;if(m&support){support|=m;kept.push(g);}}
    return kept.reverse();
  }
  function hmap(p,q){const b=1<<q,x=xx(p),z=zz(p);return ((x&b)!==0)===((z&b)!==0)?p:key(x^b,z^b);}
  function backward(gs,obs,cap=limit){
    let s=new Set(obs),max=s.size,visits=0,fallback=false;const kept=[],dropped=[];
    for(let j=gs.length-1;j>=0;j--){
      const g=gs[j];
      if(fallback){kept.push(g);continue;}
      visits+=s.size;const next=new Set();let changes=false;
      if(g.h!==undefined){
        const b=1<<g.h;
        for(const p of s){if((xx(p)|zz(p))&b)changes=true;next.add(hmap(p,g.h));}
      }else{
        const q=key(0,g.mask),k=reduce(g.k);
        for(const p of s){
          if(!k||!anti(q,p)){next.add(p);continue;}
          changes=true;
          if(mod(k-D/4,D/2)!==0)next.add(p); // cos(2 theta) != 0
          if(mod(k,D/2)!==0)next.add(p^q); // sin(2 theta) != 0
        }
      }
      if(changes)kept.push(g);else dropped.push(j);
      s=next;max=Math.max(max,s.size);
      if(s.size>cap)fallback=true; // keep entire earlier prefix, no further claims
    }
    return {gates:kept.reverse(),dropped,peakSupport:max,visits,fallback};
  }
  function propagate(gs,obs){
    let terms=new Map([[obs,1]]),peak=1,visits=0;
    for(let j=gs.length-1;j>=0;j--){
      const g=gs[j],next=new Map();visits+=terms.size;
      const add=(p,c)=>{if(c!==0)next.set(p,(next.get(p)||0)+c)};
      for(const [p,c] of terms){
        if(g.h!==undefined){
          const b=1<<g.h;add(hmap(p,g.h),((xx(p)&zz(p)&b)?-1:1)*c);
        }else{
          const q=key(0,g.mask),k=reduce(g.k);
          if(!anti(q,p)||k===0){add(p,c);continue;}
          const r=p^q,theta=2*Math.PI*k/D;
          // P_q P_p = i^e P_r, so -i P_q P_p = i^(e-1) P_r.
          const e=mod(pc(xx(q)&zz(q))+pc(xx(p)&zz(p))-pc(xx(r)&zz(r))+2*pc(zz(q)&xx(p))-1,4);
          check(e===0||e===2,"Hermitian multiplication");
          const cos=mod(k-D/4,D/2)===0?0:Math.cos(theta);
          const sin=mod(k,D/2)===0?0:Math.sin(theta);
          add(p,c*cos);add(r,c*sin*(e===0?1:-1));
        }
      }
      terms=new Map([...next].filter(([,c])=>c!==0));peak=Math.max(peak,terms.size);
    }
    return {terms,peak,visits};
  }
  function state(gs,input){
    let r=input.r.slice(),i=input.i.slice();
    for(const g of gs){
      if(g.h!==undefined){const b=1<<g.h;for(let j=0;j<N;j++)if(!(j&b)){const k=j|b;for(const a of [r,i]){const x=a[j],y=a[k];a[j]=(x+y)*Math.SQRT1_2;a[k]=(x-y)*Math.SQRT1_2;}}}
      else for(let j=0;j<N;j++){const a=Math.PI*g.k/D*(pc(g.mask&j)%2?-1:1),c=Math.cos(a),s=Math.sin(a),x=r[j],y=i[j];r[j]=c*x-s*y;i[j]=s*x+c*y;}
    }return {r,i};
  }
  function expect(s,p){
    const x=xx(p),z=zz(p),e=pc(x&z)%4;
    let v=0;for(let j=0;j<N;j++){
      const k=j^x,phase=mod(e+2*(pc(z&j)%2),4),a=s.r[j],b=s.i[j];
      const r=phase===0?a:phase===1?-b:phase===2?-a:b;
      const i=phase===0?b:phase===1?a:phase===2?-b:-a;
      v+=s.r[k]*r+s.i[k]*i;
    }return v;
  }
  function lazyExpect(input,terms){let v=0;for(const [p,c] of terms)v+=c*expect(input,p);return v}
  function cost(gs){
    const layers=Array(n).fill(0);let one=0,two=0;
    function emit(qs){const l=1+Math.max(...qs.map(q=>layers[q]));for(const q of qs)layers[q]=l;if(qs.length===1)one++;else two++;}
    for(const g of gs){if(g.h!==undefined){emit([g.h]);continue;}const qs=Array.from({length:n},(_,q)=>q).filter(q=>g.mask&(1<<q));const t=qs.pop();for(const c of qs)emit([c,t]);emit([t]);for(const c of qs.reverse())emit([c,t]);}
    return {terms:gs.length,one,two,depth:Math.max(...layers)};
  }
  const local={
    "0":{a:[1,0],b:[0,0],bloch:[0,0,1]},
    "1":{a:[0,1],b:[0,0],bloch:[0,0,-1]},
    "+":{a:[Math.SQRT1_2,Math.SQRT1_2],b:[0,0],bloch:[1,0,0]},
    "-":{a:[Math.SQRT1_2,-Math.SQRT1_2],b:[0,0],bloch:[-1,0,0]},
    "i":{a:[Math.SQRT1_2,0],b:[0,Math.SQRT1_2],bloch:[0,1,0]}
  };
  const patterns=["+++++","0+i1+","1i+0-"];
  function productInput(pattern){
    const r=[],i=[];
    for(let j=0;j<N;j++){
      let a=1,b=0;
      for(let q=0;q<n;q++){const l=local[pattern[q]],k=(j>>q)&1,c=l.a[k],d=l.b[k];[a,b]=[a*c-b*d,a*d+b*c];}
      r.push(a);i.push(b);
    }
    return {r,i};
  }
  function productExpect(pattern,terms){
    // No full state vector or dense tensor is materialized.
    let sum=0,nonzero=0;
    for(const [p,c] of terms){
      let w=c;
      for(let q=0;q<n&&w!==0;q++){
        const b=1<<q,x=!!(xx(p)&b),z=!!(zz(p)&b);
        if(x||z)w*=local[pattern[q]].bloch[x?(z?1:0):2];
      }
      if(w!==0){sum+=w;nonzero++;}
    }
    return {sum,nonzero};
  }
  function qasm(gs,obs,pattern){
    const lines=["OPENQASM 2.0;",'include "qelib1.inc";',`qreg q[${n}];`,`creg c[${n}];`];
    // Product-state input and basis rotations for one requested Pauli observable.
    for(let q=0;q<n;q++){
      const p=pattern[q];
      if(p==="1")lines.push(`x q[${q}];`);
      if(p==="+"||p==="-"||p==="i")lines.push(`h q[${q}];`);
      if(p==="-")lines.push(`z q[${q}];`);
      if(p==="i")lines.push(`s q[${q}];`);
    }
    for(const g of gs){
      if(g.h!==undefined){lines.push(`h q[${g.h}];`);continue;}
      const qs=Array.from({length:n},(_,q)=>q).filter(q=>g.mask&(1<<q));const t=qs.pop();
      for(const c of qs)lines.push(`cx q[${c}],q[${t}];`);
      lines.push(`rz(${-2*g.k}*pi/${D}) q[${t}];`);
      for(const c of qs.reverse())lines.push(`cx q[${c}],q[${t}];`);
    }
    for(let q=0;q<n;q++){const b=1<<q;if(xx(obs)&b){if(zz(obs)&b)lines.push(`sdg q[${q}];`);lines.push(`h q[${q}];`);}if((xx(obs)|zz(obs))&b)lines.push(`measure q[${q}] -> c[${q}];`);}
    return lines.join("\n")+"\n";
  }
  const families=["commuting_readout","localized","generic","dense_mixing"],cases=[],exports=[];
  const obs=[key(0,1),key(2,0),key(4,4)];
  function circuit(root,family){
    const r=rng(root),pick=m=>Math.floor(r()*m),angles=[1,17,73,128,256,512,-29,-213],gs=[];
    for(let k=0;k<10;k++){
      for(let j=0;j<4;j++){
        const a=pick(n),b=(a+1+pick(n-1))%n,mask=(1<<a)|(1<<b);
        if(family==="commuting_readout"){gs.push(Z(mask,angles[pick(angles.length)]));if(j%2===0)gs.push(H(1+pick(n-1)));}
        else if(family==="localized"){const m=j===0?3:((1<<(2+pick(3)))|(1<<(2+pick(3))));gs.push(Z(m,angles[pick(angles.length)]));if(j%2===0)gs.push(H(j===0?pick(2):2+pick(3)));}
        else if(family==="generic"){gs.push(Z(mask,angles[pick(angles.length)]));if(r()<.7)gs.push(H(pick(n)));}
        else{gs.push(Z(1+pick(N-1),angles[1+pick(3)]),H(pick(n)),H(pick(n)));}
      }
    }return gs;
  }
  function inputs(root){
    const r=rng(root);const out=[{r:Array(N).fill(1/Math.sqrt(N)),i:Array(N).fill(0)}];
    for(let j=0;j<3;j++){
      let a=Array.from({length:N},()=>2*r()-1),b=Array.from({length:N},()=>2*r()-1),norm=Math.sqrt(a.reduce((s,v,k)=>s+v*v+b[k]*b[k],0));
      out.push({r:a.map(x=>x/norm),i:b.map(x=>x/norm)});
    }return out;
  }
  for(const family of families)for(let root=0;root<16;root++){
    const id=93000+root,base=circuit(id,family),fused=fuse(base),input=inputs(95000+root);
    for(const mode of ["single","joint"]){
      const os=mode==="single"?obs.slice(0,1):obs;
      const structural=cone(fused,os),sieve=backward(fused,os),uncapped=backward(fused,os,N*N),r=rng(97000+root);
      // Blind deletion at the same logical gate count (not same physical depth).
      const order=fused.map((_,j)=>({j,r:r()})).sort((a,b)=>a.r-b.r);
      const deleted=new Set(order.slice(0,sieve.dropped.length).map(x=>x.j)),blind=fused.filter((_,j)=>!deleted.has(j));
      let err=0,errCone=0,errFuse=0,errUncapped=0,errLazy=0,errBlind=0,lazyVisits=0,lazyPeak=0,productError=0,productNonzero=0;
      const lazy=os.map(p=>propagate(sieve.gates,p));
      for(const v of lazy){lazyVisits+=v.visits;lazyPeak=Math.max(lazyPeak,v.peak);}
      for(const x of input){
        const outputs=[base,fused,structural,sieve.gates,uncapped.gates,blind].map(gs=>state(gs,x));
        for(let j=0;j<os.length;j++){
          const p=os[j],v=outputs.map(s=>expect(s,p)),t=v[0];
          errFuse=Math.max(errFuse,Math.abs(t-v[1]));errCone=Math.max(errCone,Math.abs(t-v[2]));err=Math.max(err,Math.abs(t-v[3]));errUncapped=Math.max(errUncapped,Math.abs(t-v[4]));errBlind=Math.max(errBlind,Math.abs(t-v[5]));errLazy=Math.max(errLazy,Math.abs(t-lazyExpect(x,lazy[j].terms)));
        }
      }
      for(const pattern of patterns){
        const input=productInput(pattern),out=state(base,input);
        for(let j=0;j<os.length;j++){
          const v=productExpect(pattern,lazy[j].terms);
          productError=Math.max(productError,Math.abs(v.sum-expect(out,os[j])));
          productNonzero+=v.nonzero;
        }
      }
      check(Math.max(err,errFuse,errCone,errUncapped,errLazy,productError)<1e-10,"observable replay");
      check(sieve.gates.length<=fused.length&&uncapped.gates.length<=sieve.gates.length,"retention counts");
      const bc=cost(base),fc=cost(fused),cc=cost(structural),sc=cost(sieve.gates),uc=cost(uncapped.gates);
      cases.push({family,root:id,mode,base:bc,fused:fc,cone:cc,sieve:sc,uncapped:uc,blind:cost(blind),err,errFuse,errCone,errUncapped,errLazy,errBlind,lazyVisits,lazyPeak,productError,productNonzero,supportVisits:sieve.visits,peakSupport:sieve.peakSupport,fallback:sieve.fallback});
      if(root===0&&mode==="single"){
        for(const pattern of patterns.slice(0,2)){
          const product=productInput(pattern),expected=expect(state(base,product),obs[0]);
          exports.push({family,root:id,pattern,observable:"Z0",mask:1,expected,blindExpected:expect(state(blind,product),obs[0]),variants:{fused:qasm(fused,obs[0],pattern),cone:qasm(structural,obs[0],pattern),sieve:qasm(sieve.gates,obs[0],pattern),blind:qasm(blind,obs[0],pattern)}});
        }
      }
    }
  }
  // Protect Y signs under H and Clifford rotation. Connected entangler may be
  // deleted for Z readout, but the same gate affects coherent X readout.
  const plus=inputs(1)[0],z0=obs[0],x0=key(1,0),y0=key(1,1);
  check(backward([H(0)],[y0]).gates.length===1,"H flips Y sign");
  const fixture=[Z(3,256)];
  check(backward(fixture,[z0]).gates.length===0&&backward(fixture,[x0]).gates.length===1,"observable-specific deletion");
  check(Math.abs(expect(state(fixture,plus),x0)-expect(plus,x0))>.5,"coherent negative control");
  const c=propagate([Z(1,256)],x0);check(c.terms.size===1&&Math.abs(Math.abs(c.terms.get(y0))-1)<1e-12,"Clifford quarter turn");
  const summary={};const mean=(a,f)=>a.reduce((s,v)=>s+f(v),0)/a.length;
  for(const family of families)for(const mode of ["single","joint"]){
    const a=cases.filter(x=>x.family===family&&x.mode===mode);
    summary[family+"/"+mode]={depth:Object.fromEntries(["base","fused","cone","sieve","uncapped","blind"].map(k=>[k,mean(a,x=>x[k].depth)])),twoQ:Object.fromEntries(["base","fused","cone","sieve","uncapped","blind"].map(k=>[k,mean(a,x=>x[k].two)])),maxExactError:Math.max(...a.map(x=>Math.max(x.err,x.errLazy,x.errUncapped,x.productError))),blindFailures:a.filter(x=>x.errBlind>1e-3).length,fallbacks:a.filter(x=>x.fallback).length,meanLazyVisits:mean(a,x=>x.lazyVisits),meanLazyPeak:mean(a,x=>x.lazyPeak),meanProductNonzero:mean(a,x=>x.productNonzero)/(patterns.length*(mode==='single'?1:3))};
  }
  return {experiment:"TGR-QSIEVE-02",n,limit,checks,summary,cases,exports};
}
console.log(JSON.stringify(experiment(),null,2));
