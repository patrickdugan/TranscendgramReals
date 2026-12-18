"use strict";
function experiment(mode){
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
  function offgrid(){
    function matvec(a,x){return a.map(row=>dot(row,x))}
    function solve(A,b){
      const m=A.map((r,i)=>[...r,b[i]]),n=b.length;
      for(let k=0;k<n;k++){
        let p=k;for(let i=k+1;i<n;i++)if(Math.abs(m[i][k])>Math.abs(m[p][k]))p=i;
        [m[k],m[p]]=[m[p],m[k]];const d=m[k][k];if(Math.abs(d)<1e-13)throw Error("singular fit");
        for(let j=k;j<=n;j++)m[k][j]/=d;
        for(let i=0;i<n;i++)if(i!==k){const x=m[i][k];for(let j=k;j<=n;j++)m[i][j]-=x*m[k][j];}
      }return m.map(r=>r[n]);
    }
    function gram(X,ridge){
      const n=X[0].length;
      return Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>X.reduce((s,x)=>s+x[i]*x[j],0)+(i===j?ridge:0)));
    }
    function fit(X,y,ridge=1e-6){return solve(gram(X,ridge),X[0].map((_,j)=>X.reduce((s,x,i)=>s+x[j]*y[i],0)));}
    function phaseBasis(w,t){return [1,Math.cos(w*t),Math.sin(w*t)]}
    function phaseProjection(w){
      const X=Array.from({length:P+1},(_,t)=>phaseBasis(w,t)),G=gram(X,1e-6);
      return Array.from({length:3},(_,i)=>{const e=zero(3);e[i]=1;const v=solve(G,e);return X.map(x=>dot(x,v));});
    }
    function phaseFit(proj,y){return matvec(proj,y)}
    function prepare(p,dev){
      const f=dev.map(s=>forward(p,s.x,P)),ys=f.map(t=>t.y.map(y=>y[0]));
      let best={mse:Infinity};
      // Grid is fixed; all frequency selection uses only development prefixes.
      for(let k=1;k<256;k++){
        const omega=Math.PI*k/256,proj=phaseProjection(omega),X=Array.from({length:P+1},(_,t)=>phaseBasis(omega,t));let sse=0;
        for(const y of ys){const a=phaseFit(proj,y);for(let t=0;t<=P;t++)sse+=(dot(X[t],a)-y[t])**2;}
        if(sse<best.mse)best={omega,mse:sse,proj};
      }
      const X=[],Y=[],states=[],next=[];
      for(let i=0;i<f.length;i++){
        const y=ys[i];for(let t=1;t<P;t++){X.push([1,y[t],y[t-1]]);Y.push(y[t+1]);}
        for(let t=0;t<P;t++){states.push(f[i].h[t]);next.push(f[i].h[t+1]);}
      }
      const ar=fit(X,Y,.001),A=Array.from({length:H},(_,j)=>fit(states,next.map(x=>x[j]),.001));
      const read=p.slice(H*H,H*H+H);
      const rows=[read];for(let j=1;j<=P;j++)rows.push(Array.from({length:H},(_,i)=>rows[j-1].reduce((s,x,k)=>s+x*A[k][i],0)));
      const absRows=[read.map(Math.abs)],W=Array.from({length:H},(_,i)=>p.slice(i*H,(i+1)*H));
      for(let j=1;j<=P;j++)absRows.push(Array.from({length:H},(_,i)=>absRows[j-1].reduce((s,x,k)=>s+x*Math.abs(W[k][i]),0)));
      const L=Math.max(...W.map(row=>row.reduce((s,x)=>s+Math.abs(x),0)));
      const L1=Math.max(...Array.from({length:H},(_,j)=>W.reduce((s,row)=>s+Math.abs(row[j]),0)));
      const S=W.map((_,i)=>W.map((_,j)=>W.reduce((s,row)=>s+row[i]*row[j],0)));
      let M=S;
      for(let k=0;k<3;k++)M=M.map(row=>M[0].map((_,j)=>row.reduce((s,x,i)=>s+x*M[i][j],0)));
      const norm2=Math.min(Math.sqrt(L*L1),Math.sqrt(W.reduce((s,row)=>s+l2(row),0)),Math.max(0,M.reduce((s,row,i)=>s+row[i],0))**(1/16));
      return {best,ar,rows,absRows,L,norm2,read,choice:select(p,dev)};
    }
    if(mode==="helpers")return {train,make,forward,prepare,P,H,O,ROOTS,sign,dot};
    const allcases=[];
    for(const kind of ["periodic","detuned"])for(let i=0;i<ROOTS;i++){
      const seed=81000+i+(kind==="detuned"?100:0),p=train(seed,kind),dev=make(seed+20000,48,kind),test=make(seed+40000,96,kind),c=prepare(p,dev);
      const arms=["full","persist","periodic","causal","phase","ar2","linear_map"],stats=Object.fromEntries(arms.map(k=>[k,{mse:0,taskAcc:0,disagreement:0,guarded:0,guardedErrors:0,endpointGuarded:0,endpointTaskAcc:0}]));
      let count=0,maxBoundRatio=0;
      for(const s of test){
        const f=forward(p,s.x,2*P),y=f.y.map(z=>z[0]),d=modes(f.h),a=phaseFit(c.best.proj,y.slice(0,P+1));
        const defect=f.h[P].map((v,i)=>Math.abs(v-f.h[0][i])),norm=Math.sqrt(l2(defect)),w2=Math.sqrt(l2(c.read)),w1=c.read.reduce((s,x)=>s+Math.abs(x),0);
        let prev=y[P-1],last=y[P];
        for(let j=1;j<=P;j++){
          const ar=c.ar[0]+c.ar[1]*last+c.ar[2]*prev;prev=last;last=ar;
          const actual=y[P+j],target=s.target(P+j)[0];
          const preds={full:actual,persist:y[P],periodic:y[j%P],causal:dot(c.read,d.reconstruct(c.choice.causalMask,j)),phase:dot(phaseBasis(c.best.omega,P+j),a),ar2:ar,linear_map:dot(c.rows[j],f.h[P])};
          const loose=w1*c.L**j*maxabs(defect),tight=Math.min(loose,dot(c.absRows[j],defect),w2*c.norm2**j*norm);
          check(Math.abs(actual-y[j])<=tight+1e-10,"tight period error");
          maxBoundRatio=Math.max(maxBoundRatio,tight/Math.max(loose,1e-30));
          for(const k of arms){
            const pred=preds[k],r=stats[k];r.mse+=(pred-target)**2;r.taskAcc+=+(sign(pred)===sign(target));r.disagreement+=+(sign(pred)!==sign(actual));
            if(j===P)r.endpointTaskAcc+=+(sign(pred)===sign(target));
            if(k!=="full"){
              const e=tight+Math.abs(pred-y[j]);check(Math.abs(actual-pred)<=e+1e-10,"tight forecast bound");
              if(Math.abs(pred)>e+1e-10){r.guarded++;r.guardedErrors+=+(sign(pred)!==sign(actual));if(j===P)r.endpointGuarded++;}
            }
          }count++;
        }
      }
      for(const r of Object.values(stats)){
        for(const k of ["mse","taskAcc","disagreement","guarded"])r[k]/=count;
        for(const k of ["endpointGuarded","endpointTaskAcc"])r[k]/=test.length;
        check(r.guardedErrors===0,"guarded decision parity");
      }
      allcases.push({kind,seed,omega:c.best.omega,ar:c.ar,L:c.L,norm2:c.norm2,maxBoundRatio,stats});
    }
    const summary={},mean=(a,f)=>a.reduce((s,x)=>s+f(x),0)/a.length;
    for(const kind of ["periodic","detuned"]){const a=allcases.filter(x=>x.kind===kind);summary[kind]={meanOmega:mean(a,x=>x.omega),omega:a.map(x=>x.omega),meanNorm2:mean(a,x=>x.norm2),arms:Object.fromEntries(Object.keys(a[0].stats).map(k=>[k,Object.fromEntries(Object.keys(a[0].stats[k]).map(m=>[m,mean(a,x=>x.stats[k][m])]))]))};}
    return {experiment:"TGR-FOURIER-LOOP-02",checks,summary,cases:allcases};
  }
  return offgrid();
}
if(typeof module!=="undefined"){module.exports={experiment};if(require.main===module)console.log(JSON.stringify(experiment(),null,2));}else console.log(JSON.stringify(experiment(),null,2));
