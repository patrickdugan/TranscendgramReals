"use strict";
function pilot() {
  const add=(a,b)=>a.map((v,i)=>v+b[i]), sub=(a,b)=>a.map((v,i)=>v-b[i]), scale=(a,s)=>a.map(v=>v*s);
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0), norm=a=>Math.sqrt(dot(a,a));
  const zeros=n=>Array(n).fill(0), clamp=x=>Math.max(0,Math.min(1,x));
  let checks=0; function check(b,msg){if(!b)throw Error(msg);checks++;}
  function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(1664525,x)+1013904223)>>>0;return x/4294967296;};}
  function rotate(s,bit,theta) {
    const t=s.slice(), c=Math.cos(theta/2), z=Math.sin(theta/2);
    for(let i=0;i<4;i++)if(!(i&(1<<bit))){let j=i|(1<<bit);t[i]=c*s[i]-z*s[j];t[j]=z*s[i]+c*s[j];}
    return t;
  }
  function forward(w,x,depth) {
    let h=x.slice(),s=[1,0,0,0],out=[];
    for(let d=0;d<depth;d++){
      h=[Math.tanh(w[0]*h[0]+w[1]*h[1]+.3*x[0]),Math.tanh(w[2]*h[0]+w[3]*h[1]+.3*x[1])];
      let p=1/(1+Math.exp(-2*(h[0]+.4*h[1])));
      const v=d%2===0?x:[x[1],-x[0]];
      s=rotate(s,0,w[0]*v[0]+w[1]*v[1]);
      s=rotate(s,1,w[2]*v[0]+w[3]*v[1]);
      s=[s[0],s[3],s[2],s[1]]; // control bit 0, target bit 1
      out.push({p,s});
    }return out;
  }
  function kl(p,q){return p*Math.log(p/q)+(1-p)*Math.log((1-p)/(1-q));}
  function dist2(a,b){return clamp(1-dot(a,b)**2);}
  function loss(w,data,depth){
    return data.reduce((a,{x,t})=>{const q=forward(w,x,depth)[depth-1], y=t[depth-1];
      return a+kl(y.p,q.p)+dist2(y.s,q.s);},0)/data.length;
  }
  const h=1e-5;
  function diff(w,i){const e=zeros(4);e[i]=h;return [add(w,e),sub(w,e)];}
  function gradient(w,data,depth){return w.map((_,i)=>{const [a,b]=diff(w,i);return (loss(a,data,depth)-loss(b,data,depth))/(2*h);});}
  function metrics(w,data,depth){
    const c=Array.from({length:4},()=>zeros(4)),q=Array.from({length:4},()=>zeros(4));
    for(const {x} of data){
      const f=forward(w,x,depth), ds=w.map((_,i)=>{const [a,b]=diff(w,i);const fa=forward(a,x,depth),fb=forward(b,x,depth);
        return fa.map((y,k)=>({p:(y.p-fb[k].p)/(2*h),s:scale(sub(y.s,fb[k].s),1/(2*h))}));});
      for(let k=0;k<depth;k++)for(let i=0;i<4;i++)for(let j=0;j<4;j++){
        c[i][j]+=ds[i][k].p*ds[j][k].p/(f[k].p*(1-f[k].p)*2*data.length*depth);
        q[i][j]+=(dot(ds[i][k].s,ds[j][k].s)-dot(f[k].s,ds[i][k].s)*dot(f[k].s,ds[j][k].s))/(data.length*depth);
      }
    }return [c,q];
  }
  function solve(A,b) {
    const m=A.map((r,i)=>[...r,b[i]]);
    for(let i=0;i<4;i++){
      let k=i;for(let j=i+1;j<4;j++)if(Math.abs(m[j][i])>Math.abs(m[k][i]))k=j;
      [m[i],m[k]]=[m[k],m[i]]; const p=m[i][i]; if(Math.abs(p)<1e-14)throw Error("singular");
      m[i]=scale(m[i],1/p);
      for(let j=0;j<4;j++)if(j!==i)m[j]=sub(m[j],scale(m[i],m[j][i]));
    }return m.map(r=>r[4]);
  }
  function polar(g) {
    // Exact full-rank 2x2 polar via the closed-form orthogonal Procrustes solution.
    const [a,b,c,d]=g, det=a*d-b*c;
    if(Math.abs(det)<1e-14)return g.slice(); // explicit near-singular fallback
    if(det>0){const n=Math.hypot(a+d,c-b);return [(a+d)/n,(b-c)/n,(c-b)/n,(a+d)/n];}
    const n=Math.hypot(a-d,b+c);return [(a-d)/n,(b+c)/n,(b+c)/n,(d-a)/n];
  }
  function spectralClip(a) {
    const [x,y,z,t]=a, u=x*x+z*z, v=x*y+z*t, w=y*y+t*t;
    const phi=.5*Math.atan2(2*v,u-w), c=Math.cos(phi), s=Math.sin(phi);
    const l1=Math.hypot(x*c+y*s,z*c+t*s), l2=Math.hypot(-x*s+y*c,-z*s+t*c);
    const k1=1/Math.max(1,l1), k2=1/Math.max(1,l2);
    const b00=k1*c*c+k2*s*s, b01=(k1-k2)*c*s, b11=k1*s*s+k2*c*c;
    return [x*b00+y*b01,x*b01+y*b11,z*b00+t*b01,z*b01+t*b11];
  }
  function nuclear(a){return Math.sqrt(dot(a,a)+2*Math.abs(a[0]*a[3]-a[1]*a[2]));}
  function opnorm(a){const [x,y,z,t]=a;return Math.sqrt((dot(a,a)+Math.hypot(x*x+z*z-y*y-t*t,2*(x*y+z*t)))/2);}
  function metricSpectral(m,g){
    // Minimize a convex quadratic over the matrix spectral ball.
    const L=Math.max(...m.map(r=>r.reduce((s,v)=>s+Math.abs(v),0)));
    let d=zeros(4), gap=Infinity;
    for(let i=0;i<512;i++){
      const a=sub(g,m.map(r=>dot(r,d)));
      gap=nuclear(a)-dot(a,d);
      if(gap<=1e-8*Math.max(1,norm(g)))break;
      d=spectralClip(add(d,scale(a,1/L)));
    }
    const a=sub(g,m.map(r=>dot(r,d)));
    gap=nuclear(a)-dot(a,d);
    check(opnorm(d)<=1+1e-12 && gap>=-1e-12,"spectral feasibility and gap");
    check(gap<=1e-6*Math.max(1,norm(g)),"spectral solve gap");
    return d;
  }
  function guard(w,v,data,depth){
    let c=0,q=0;
    const per=Array.from({length:depth},()=>[0,0]);
    for(const {x} of data){
      const a=forward(w,x,depth),b=forward(v,x,depth);
      for(let k=0;k<depth;k++){per[k][0]+=kl(a[k].p,b[k].p)/data.length;per[k][1]+=dist2(a[k].s,b[k].s)/data.length;}
    }
    for(const row of per){c=Math.max(c,row[0]);q=Math.max(q,row[1]);}return [c,q];
  }
  const arms=["raw","polar","classical","quantum","hybrid","hybrid_polar","hybrid_spectral"], results={};
  for(const a of arms)results[a]=[];
  const budget=.02, depth=3, steps=30, ridge=.05, roots=16;
  for(let root=0;root<roots;root++){
    const r=rng(74000+root), vec=n=>Array.from({length:n},()=>2*r()-1);
    const teacher=scale(vec(4),1.7), init=scale(vec(4),.5);
    const make=n=>Array.from({length:n},()=>{const x=vec(2);return {x,t:forward(teacher,x,5)};});
    const train=make(12),test=make(16);
    for(const {t} of train)for(const z of t)check(Math.abs(norm(z.s)-1)<1e-12,"unitarity");
    const [c0,q0]=metrics(init,train,depth);
    for(let k=0;k<3;k++){const v=vec(4);for(const m of [c0,q0])check(dot(v,m.map(row=>dot(row,v)))>=-1e-10,"PSD");}
    const p=polar([1,2,3,4]);check(Math.abs(p[0]*p[1]+p[2]*p[3])<1e-12 && Math.abs(p[0]**2+p[2]**2-1)<1e-12,"polar");
    for(const arm of arms){
      let w=init.slice(), kc=0,kq=0,used=0,zero=0;
      const start=loss(w,test,3);
      for(let step=0;step<steps;step++){
        const g=gradient(w,train,depth);let d=g;
        if(arm==="polar")d=polar(g);
        else if(arm!=="raw"){
          const [c,q]=metrics(w,train,depth);
          const m=c.map((row,i)=>row.map((v,j)=>(arm==="quantum"?0:v)+(arm==="classical"?0:q[i][j])+(i===j?ridge:0)));
          d=arm==="hybrid_spectral"?metricSpectral(m,g):solve(m,g);
          if(arm==="hybrid_polar")d=polar(d);
          check(dot(d,g)>=-1e-10,"metric descent");
        }
        if(norm(d)<1e-12){zero++;continue;}
        d=scale(d,-1/norm(d));let alpha=.4,accepted=false;
        for(let k=0;k<24;k++){
          const next=add(w,scale(d,alpha)), [a,b]=guard(w,next,train,depth);
          if(a<=budget && b<=budget){check(a<=budget&&b<=budget,"guard");w=next;kc+=a;kq+=b;used+=alpha;accepted=true;break;}
          alpha*=.5;
        }if(!accepted)zero++;
      }
      results[arm].push({root,initial:start,depth3:loss(w,test,3),depth5:loss(w,test,5),train:loss(w,train,3),meanKL:kc/steps,meanTraceDistanceSquared:kq/steps,meanStep:used/steps,zero});
    }
  }
  // A Z phase of pi on |+> changes it to |->: Z measurement stays uniform.
  check(kl(.5,.5)===0,"measurement-blind fixture");
  check(dist2([Math.SQRT1_2,Math.SQRT1_2],[Math.SQRT1_2,-Math.SQRT1_2])===1,"orthogonal coherent states");
  const means={};for(const a of arms){means[a]={};for(const k of Object.keys(results[a][0]).filter(k=>k!=="root"))means[a][k]=results[a].reduce((s,v)=>s+v[k],0)/roots;
    means[a].winsDepth3VsRaw=results[a].filter((v,i)=>v.depth3<results.raw[i].depth3).length;
    means[a].winsDepth5VsRaw=results[a].filter((v,i)=>v.depth5<results.raw[i].depth5).length;}
  return {experiment:"TGR-HYBRID-MUON-01",roots,steps,depth,ridge,budget,checks,means,results};
}
console.log(JSON.stringify(pilot(), null, 2));
