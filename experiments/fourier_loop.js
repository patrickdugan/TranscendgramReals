"use strict";
function experiment(){
  "use strict";
  const H=8,I=4,O=3,P=8,T=16,TRAIN=220,B=12,ROOTS=4;
  let checks=0;const check=(x,m)=>{if(!x)throw Error(m);checks++};
  const zero=n=>Array(n).fill(0),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),l2=a=>dot(a,a),maxabs=a=>Math.max(...a.map(Math.abs)),sign=x=>x>=0?1:-1;
  function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296;};}
  function sample(r,kind){
    const a=2*Math.PI*r(),b=2*Math.PI*r(),amp=.35+.15*r(),weak=.11+.05*r(),w=kind==="periodic"?Math.PI/2:1.32,v=kind==="periodic"?Math.PI/4:.59;
    const at=t=>[amp*Math.cos(a+w*t),amp*Math.sin(a+w*t),weak*Math.cos(b+v*t),weak*Math.sin(b+v*t)];
    return {x:[...at(0),...zero(H-I)],target:t=>{const z=at(t);return [z[2]/.135,z[0]/.425,z[1]/.425]}};
  }
  function make(seed,n,kind){const r=rng(seed);return Array.from({length:n},()=>sample(r,kind))}
  function forward(p,x,t){
    const h=[x.slice()],y=[];
    for(let k=0;k<=t;k++){
      y.push(Array.from({length:O},(_,j)=>dot(p.slice(H*H+j*H,H*H+(j+1)*H),h[k])));
      if(k<t){const a=h[k];h.push(Array.from({length:H},(_,i)=>Math.tanh(dot(p.slice(i*H,(i+1)*H),a))));}
    }return {h,y};
  }
  function train(seed,kind){
    const r=rng(seed),p=Array.from({length:H*H+O*H},()=>.12*(2*r()-1));
    // Mild input/readout alignment, no teacher rotation matrix or frequencies.
    for(let i=0;i<H;i++)p[i*H+i]+=.7;
    p[H*H+2]+=3;p[H*H+H]+=1;p[H*H+2*H+1]+=1;
    const m=zero(p.length),v=zero(p.length),rr=rng(seed+10000);
    for(let step=1;step<=TRAIN;step++){
      const g=zero(p.length),depth=step<=45?4:step<=100?8:T;
      for(let n=0;n<B;n++){
        const s=sample(rr,kind),f=forward(p,s.x,depth);let adj=zero(H);
        for(let t=depth;t>=0;t--){
          const a=f.h[t],target=s.target(t),dy=f.y[t].map((v,k)=>(v-target[k])/(B*(depth+1)*O));
          for(let j=0;j<O;j++)for(let i=0;i<H;i++){g[H*H+j*H+i]+=dy[j]*a[i];adj[i]+=dy[j]*p[H*H+j*H+i];}
          if(t){const dz=adj.map((v,i)=>v*(1-a[i]*a[i])),prev=f.h[t-1],back=zero(H);
            for(let i=0;i<H;i++)for(let j=0;j<H;j++){g[i*H+j]+=dz[i]*prev[j];back[j]+=p[i*H+j]*dz[i];}
            adj=back;
          }
        }
      }
      const scale=Math.min(1,2/Math.max(1e-30,Math.sqrt(l2(g))));
      for(let i=0;i<p.length;i++){
        const d=g[i]*scale;m[i]=.9*m[i]+.1*d;v[i]=.999*v[i]+.001*d*d;
        p[i]-=.008*(m[i]/(1-.9**step))/(Math.sqrt(v[i]/(1-.999**step))+1e-8);
      }
    }return p;
  }
  function modes(h){
    const co=[],si=[];
    for(let k=0;k<=P/2;k++){
      const c=zero(H),s=zero(H),factor=(k===0||k===P/2)?1/P:2/P;
      for(let t=0;t<P;t++){
        const a=2*Math.PI*k*t/P;
        for(let j=0;j<H;j++){c[j]+=factor*h[t][j]*Math.cos(a);s[j]+=factor*h[t][j]*Math.sin(a);}
      }
      co.push(c);si.push(s);
    }
    function group(k,t){const a=2*Math.PI*k*t/P;return co[k].map((v,j)=>v*Math.cos(a)+si[k][j]*Math.sin(a));}
    function reconstruct(ks,t){const out=zero(H);for(const k of ks){const a=group(k,t);for(let j=0;j<H;j++)out[j]+=a[j];}return out;}
    return {group,reconstruct};
  }
  const all=Array.from({length:P/2+1},(_,i)=>i);
  function quality(p,data,depth){
    let sq=0,acc=0,count=0;
    for(const s of data){const f=forward(p,s.x,depth);for(let t=1;t<=depth;t++){const y=s.target(t);sq+=f.y[t].reduce((a,v,k)=>a+(v-y[k])**2,0)/O;acc+=+(sign(f.y[t][0])===sign(y[0]));count++;}}
    return {mse:sq/count,acc:acc/count};
  }
  function select(p,data){
    const w=p.slice(H*H,H*H+H),energy=zero(all.length),causal=zero(all.length);
    for(const s of data){
      const f=forward(p,s.x,P),d=modes(f.h);
      for(let t=0;t<P;t++){
        const y=f.y[t][0],target=s.target(t)[0];
        const recon=d.reconstruct(all,t);check(maxabs(recon.map((v,i)=>v-f.h[t][i]))<1e-12,"real conjugate reconstruction");
        for(const k of all){const g=d.group(k,t),effect=dot(w,g);energy[k]+=l2(g);causal[k]+=(y-effect-target)**2-(y-target)**2;}
      }
    }
    const rank=a=>all.slice().sort((i,j)=>a[j]-a[i]||i-j);
    return {energy,causal,energyMask:rank(energy).slice(0,1),causalMask:rank(causal).slice(0,1)};
  }
  function evaluate(p,data,choice){
    const w=p.slice(H*H,H*H+H),w1=w.reduce((s,x)=>s+Math.abs(x),0),L=Math.max(...Array.from({length:H},(_,i)=>p.slice(i*H,(i+1)*H).reduce((s,x)=>s+Math.abs(x),0)));
    const arms=["full","persist","periodic","energy","causal","linear"];
    const rows=Object.fromEntries(arms.map(k=>[k,{mse:0,disagreement:0,taskAcc:0,certified:0,certErrors:0,terminalCertified:0,terminalTaskAcc:0}]));
    const causal=choice.causalMask[0],energy=choice.energyMask[0];
    let count=0,ablation={baseMSE:0,causalAblateMSE:0,energyAblateMSE:0,causalFlipMSE:0,shamFlipMSE:0,phaseTransplantMSE:0},acount=0,delta=0;
    // Fit scalar autoregression on dev-independent prefix, affine using last 4 points.
    function linearForecast(y,s){
      const a=y.slice(P-4,P),b=y.slice(P-3,P+1);
      const ax=a.reduce((s,v)=>s+v,0)/4,bx=b.reduce((s,v)=>s+v,0)/4;
      const c=a.reduce((s,v,i)=>s+(v-ax)*(b[i]-bx),0),v=a.reduce((s,x)=>s+(x-ax)**2,0);
      const k=Math.max(-1,Math.min(1,c/Math.max(v,1e-12))),bias=bx-k*ax;
      let x=y[P];for(let j=0;j<s;j++)x=k*x+bias;return x;
    }
    for(let ix=0;ix<data.length;ix++){
      const s=data[ix],f=forward(p,s.x,2*P),d=modes(f.h),donor=forward(p,data[(ix+1)%data.length].x,P),dd=modes(donor.h);
      const y=f.y.map(v=>v[0]),def=maxabs(f.h[P].map((v,i)=>v-f.h[0][i]));delta+=def;
      const sham=all.find(k=>k!==causal&&k!==energy)??all.find(k=>k!==causal);
      for(let t=0;t<P;t++){
        const target=s.target(t)[0],base=y[t],ce=dot(w,d.group(causal,t)),ee=dot(w,d.group(energy,t)),se=dot(w,d.group(sham,t)),de=dot(w,dd.group(causal,t));
        ablation.baseMSE+=(base-target)**2;ablation.causalAblateMSE+=(base-ce-target)**2;ablation.energyAblateMSE+=(base-ee-target)**2;ablation.causalFlipMSE+=(base-2*ce-target)**2;ablation.shamFlipMSE+=(base-2*se-target)**2;ablation.phaseTransplantMSE+=(base-ce+de-target)**2;acount++;
      }
      for(let j=1;j<=P;j++){
        const t=P+j,actual=y[t],target=s.target(t)[0],periodic=y[j%P];
        const preds={full:actual,persist:y[P],periodic,energy:dot(w,d.reconstruct(choice.energyMask,j)),causal:dot(w,d.reconstruct(choice.causalMask,j)),linear:linearForecast(y,j)};
        // Global real-arithmetic bound from autonomous recurrence and cached period defect.
        // Use actual cached h_j (including h_P at j=P) as reference.
        const bound=w1*(L**j)*def;
        check(Math.abs(actual-y[j])<=bound+1e-10,"period defect bound");
        for(const k of arms){
          const v=preds[k],a=rows[k];a.mse+=(v-target)**2;a.disagreement+=+(sign(v)!==sign(actual));a.taskAcc+=+(sign(v)===sign(target));
          if(j===P)a.terminalTaskAcc+=+(sign(v)===sign(target));
          if(k!=="full"){
            const b=bound+Math.abs(v-y[j]);
            check(Math.abs(actual-v)<=b+1e-10,"prediction error bound");
            if(Math.abs(v)>b+1e-10){a.certified++;a.certErrors+=+(sign(v)!==sign(actual));if(j===P)a.terminalCertified++;}
          }
        }count++;
      }
    }
    for(const a of Object.values(rows)){
      for(const k of ["mse","disagreement","taskAcc","certified"])a[k]/=count;
      for(const k of ["terminalCertified","terminalTaskAcc"])a[k]/=data.length;
      check(a.certErrors===0,"guarded decisions");
    }
    for(const k in ablation)ablation[k]/=acount;
    return {L,meanPeriodDefect:delta/data.length,arms:rows,ablation};
  }
  const cases=[];
  for(const kind of ["periodic","detuned"])for(let i=0;i<ROOTS;i++){
    const seed=81000+i+(kind==="detuned"?100:0),p=train(seed,kind),dev=make(seed+20000,48,kind),test=make(seed+30000,96,kind);
    const choice=select(p,dev),q=quality(p,test,T),e=evaluate(p,test,choice);
    check(p.every(Number.isFinite),"training finite");
    cases.push({kind,seed,quality:q,choice,...e});
  }
  const mean=(a,f)=>a.reduce((s,x)=>s+f(x),0)/a.length,summary={};
  for(const kind of ["periodic","detuned"]){
    const a=cases.filter(x=>x.kind===kind);summary[kind]={
      trainedMSE:mean(a,x=>x.quality.mse),trainedAccuracy:mean(a,x=>x.quality.acc),meanL:mean(a,x=>x.L),meanPeriodDefect:mean(a,x=>x.meanPeriodDefect),
      selectedEnergy:a.map(x=>x.choice.energyMask[0]),selectedCausal:a.map(x=>x.choice.causalMask[0]),
      arms:Object.fromEntries(Object.keys(a[0].arms).map(k=>[k,Object.fromEntries(Object.keys(a[0].arms[k]).map(m=>[m,mean(a,x=>x.arms[k][m])]))])),
      ablation:Object.fromEntries(Object.keys(a[0].ablation).map(k=>[k,mean(a,x=>x.ablation[k])]))
    };
  }
  return {experiment:"TGR-FOURIER-LOOP-01",H,O,P,T,TRAIN,B,ROOTS,checks,summary,cases};
}
console.log(JSON.stringify(experiment(),null,2));
