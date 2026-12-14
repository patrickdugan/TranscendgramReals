"use strict";
function experiment(){
  "use strict";
  let checks=0;const check=(x,m)=>{if(!x)throw Error(m);checks++};
  const range=n=>Array.from({length:n},(_,i)=>i);
  function normalize(F){
    const n=F.length;
    if(!n||F.some(a=>!a.length||a.some(y=>!Number.isInteger(y)||y<0||y>=n)))throw Error("total finite relation required");
    return F.map(a=>[...new Set(a)].sort((a,b)=>a-b));
  }
  function advance(F,S){return new Set([...S].flatMap(x=>F[x]));}
  function stableImage(F){let S=new Set(range(F.length));for(let k=0;k<F.length;k++)S=advance(F,S);return S;}
  function ids(xs){const m=new Map();return xs.map(x=>{if(!m.has(x))m.set(x,m.size);return m.get(x)});}
  function maximal(F){
    const n=F.length,p=range(n);let merged=0,passes=0;
    function find(x){while(p[x]!==x){p[x]=p[p[x]];x=p[x];}return x;}
    function union(x,y){x=find(x);y=find(y);if(x===y)return false;p[Math.max(x,y)]=Math.min(x,y);merged++;return true;}
    for(const a of F)for(const z of a)union(a[0],z);
    let changed;
    do{
      changed=false;passes++;
      const next=new Map(),prev=new Map();
      for(let x=0;x<n;x++){
        const u=find(x),v=find(F[x][0]);
        if(next.has(u))changed=union(next.get(u),v)||changed;else next.set(u,v);
        if(prev.has(v))changed=union(prev.get(v),u)||changed;else prev.set(v,u);
      }
    }while(changed);
    const q=ids(range(n).map(find)),m=Math.max(...q)+1,g=Array(m).fill(-1);
    for(let x=0;x<n;x++)for(const z of F[x]){
      if(g[q[x]]!==-1&&g[q[x]]!==q[z])throw Error("closure failed");
      g[q[x]]=q[z];
    }
    check(new Set(g).size===m,"permutation");
    return {q,g,merged,passes};
  }
  function compile(F0,a){
    const F=normalize(F0),n=F.length;if(a.length!==n)throw Error("label count");
    const C=stableImage(F),max=maximal(F),v=Array(max.g.length).fill(null);
    for(const x of C){
      const j=max.q[x];if(v[j]!==null&&v[j]!==a[x])return {status:"IMPOSSIBLE",max,stable:C.size,conflictClass:j};
      v[j]=a[x];
    }
    check(v.every(x=>x!==null),"all quotient states represented on stable image");
    let b=ids(v);
    while(true){const next=ids(b.map((x,j)=>x+"/"+b[max.g[j]]));if(next.every((x,j)=>x===b[j]))break;b=next;}
    const q=max.q.map(x=>b[x]),m=Math.max(...q)+1,g=Array(m).fill(-1),y=Array(m).fill(null);
    for(let j=0;j<b.length;j++){g[b[j]]=b[max.g[j]];y[b[j]]=v[j];}
    // bad_k[x] means some length-k path reaches an output disagreement.
    let bad=range(n).map(x=>a[x]!==y[q[x]]),T=Array(n).fill(0);
    for(let k=0;k<n;k++){for(let x=0;x<n;x++)if(bad[x])T[x]=k+1;bad=F.map(s=>s.some(z=>bad[z]));}
    check(!bad.some(Boolean),"no disagreement at stable horizon");
    return {status:"PASS",max,stable:C.size,q,g,y,T};
  }
  function verify(F,a,c){
    if(c.status!=="PASS")return false;
    const n=F.length,m=c.g.length;
    if(c.q.length!==n||c.T.length!==n||c.y.length!==m||!m||new Set(c.g).size!==m||c.g.some(x=>!Number.isInteger(x)||x<0||x>=m)||c.q.some(x=>!Number.isInteger(x)||x<0||x>=m)||c.T.some(x=>!Number.isInteger(x)||x<0||x>n))return false;
    for(let x=0;x<n;x++)for(const z of F[x])if(c.q[z]!==c.g[c.q[x]])return false;
    // Independent forward set verifier; compare the smallest sufficient threshold.
    for(let x=0;x<n;x++){
      let S=new Set([x]),j=c.q[x],last=-1;
      for(let k=0;k<=n;k++){
        if([...S].some(z=>a[z]!==c.y[j]))last=k;
        S=advance(F,S);j=c.g[j];
      }
      if(last>=n||last+1!==c.T[x])return false;
    }
    return [...stableImage(F)].every(x=>a[x]===c.y[c.q[x]]);
  }
  function* partitions(n,a=[0]){if(a.length===n){yield a;return;}for(let j=0;j<=Math.max(...a)+1;j++)yield* partitions(n,[...a,j]);}
  function induced(F,p){
    const m=Math.max(...p)+1,g=Array(m).fill(-1);
    for(let x=0;x<F.length;x++)for(const z of F[x]){const u=p[x],v=p[z];if(g[u]!==-1&&g[u]!==v)return null;g[u]=v;}
    return new Set(g).size===m?g:null;
  }
  function brute(F,a,C){
    const compatible=[...partitions(F.length)].filter(p=>induced(F,p));
    const good=compatible.filter(p=>[...C].every(x=>[...C].every(z=>p[x]!==p[z]||a[x]===a[z])));
    return {compatible,good,min:good.length?Math.min(...good.map(p=>Math.max(...p)+1)):null};
  }
  function cyclePower(g,x,k){
    let a=x,l=1;while(g[a]!==x){a=g[a];l++;} // g is a permutation
    let j=Number(k%BigInt(l));while(j--)x=g[x];return x;
  }
  let relationCases=0,labelCases=0,possible=0,impossible=0,partitionChecks=0;
  for(const n of [2,3]){
    const sets=range((1<<n)-1).map(mask=>range(n).filter(x=>(mask+1)&(1<<x)));
    const total=sets.length**n;
    for(let i=0;i<total;i++){
      let k=i;const F=range(n).map(()=>{const a=sets[k%sets.length];k=Math.floor(k/sets.length);return a;});
      const C=stableImage(F),max=maximal(F);relationCases++;
      for(let mask=0;mask<1<<n;mask++){
        const a=range(n).map(x=>(mask>>x)&1),b=brute(F,a,C),c=compile(F,a);labelCases++;
        for(const p of b.compatible){check(range(n).every(x=>range(n).every(z=>max.q[x]!==max.q[z]||p[x]===p[z])),"universal maximal relation");partitionChecks++;}
        check((c.status==="PASS")===(b.min!==null),"existence vs exhaustive partition");
        if(c.status==="PASS"){possible++;check(c.g.length===b.min,"minimal eventual quotient");check(verify(F,a,c),"independent threshold checker");}
        else impossible++;
      }
    }
  }
  // Interval abstraction of a piecewise rational uncertain affine map:
  // u in [-8,8], u'=u/2 + b(p) + eta/2, eta in [-1,1].
  // 8 closed width-2 cells. Flag 2 may advance to 1 or 0; 1 goes to 0.
  function fixture(periods,root){
    const state=[],index=new Map();
    for(let block=0;block<periods.length;block++)for(let flag=0;flag<3;flag++)for(let p=0;p<periods[block];p++)for(let u=0;u<8;u++){index.set([block,flag,p,u].join(),state.length);state.push({block,flag,p,u});}
    const id=(b,f,p,u)=>index.get([b,f,p,u].join());
    const F=state.map(({block,flag,p,u})=>{
      const L=periods[block],lo=-8+2*u,hi=lo+2,b=(p+root+block)%3-1;
      const low=lo+2*b-1,high=hi+2*b+1; // twice the output bounds
      const flags=flag===2?[0,1]:[0],next=[];
      for(const f of flags)for(let j=0;j<8;j++){const a=2*(-8+2*j),z=a+4;if(a<=high&&low<=z)next.push(id(block,f,(p+1)%L,j));}
      // Independent rational grid audit: u multiples of 1/4, eta multiples of 1/4.
      for(let uq=4*lo;uq<=4*hi;uq++)for(let eq=-4;eq<=4;eq++){
        const value=uq+8*b+eq; // 8 u'
        for(const f of flags)for(let j=0;j<8;j++)if(8*(-8+2*j)<=value&&value<=8*(-6+2*j))check(next.includes(id(block,f,(p+1)%L,j)),"interval coverage");
      }
      return next;
    });
    const a=state.map(s=>Number(s.p===0)^(s.flag===2||s.flag===1&&s.u%2?1:0));
    const C=stableImage(F),x=[...C].find(i=>state[i].block===0&&state[i].p===0);
    const fault=F.map(s=>s.slice()),v=state[F[x][0]],extra=id(v.block,0,(v.p+1)%periods[0],v.u);fault[x].push(extra);
    return {state,F,a,fault,x,extra};
  }
  const cases=[];
  for(let root=0;root<8;root++){
    const periods=[[5,7],[7,11],[11,13],[5,13]][root%4],{state,F,a,fault,x,extra}=fixture(periods,root),c=compile(F,a),bad=compile(fault,a);
    check(c.status==="PASS"&&c.g.length===periods[0]+periods[1]&&verify(F,a,c),"interval factor");
    check(bad.status==="IMPOSSIBLE","cross-phase fault");
    check(!verify(fault,a,c),"missing-edge certificate rejected");
    // Explicit witness: before a late step, start in a stable predecessor of the fault vertex.
    const block=1,inds=range(F.length).filter(i=>state[i].block===block),localId=new Map(inds.map((v,i)=>[v,i]));
    const localF=inds.map(i=>fault[i].map(z=>localId.get(z))),localA=inds.map(i=>a[i]),local=compile(localF,localA);
    check(local.status==="PASS"&&local.g.length===periods[1]&&verify(localF,localA,local),"local salvage");
    const horizons=[0,1,2,4,8,16,32,1000000000000];let huge=0;
    for(let i=0;i<state.length;i++)for(const k of horizons)if(k>=c.T[i]){
      const s=state[i],expected=Number((s.p+k%periods[s.block])%periods[s.block]===0);
      if(k>=2){check(c.y[cyclePower(c.g,c.q[i],BigInt(k))]===expected,"long-period readout");if(k===1000000000000)huge++;}
    }
    cases.push({root,periods,states:F.length,edges:F.reduce((s,x)=>s+x.length,0),stable:c.stable,quotient:c.g.length,maximal:c.max.g.length,meanThreshold:c.T.reduce((s,x)=>s+x,0)/c.T.length,maxThreshold:Math.max(...c.T),immediate:c.T.filter(x=>x===0).length,huge,faultStatus:bad.status,faultMaximal:bad.max.g.length,localStates:inds.length,localQuotient:local.g.length});
  }
  return {experiment:"TGR-RELATION-SIEVE-01",checks,exhaustive:{relationCases,labelCases,partitionChecks,possible,impossible},cases};
}
console.log(JSON.stringify(experiment(),null,2));
