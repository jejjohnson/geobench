// The small charts of the moment page, as the page draws them. draw_moment.py gives the numbers.
{
const A='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_',el=i=>document.getElementById(i)||Object.defineProperty(document.createElementNS('http://www.w3.org/2000/svg','svg'),'clientWidth',{value:340}),css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const probe=(s,L,R,T,B,inv,say)=>{let o=s.nextElementSibling;if(!o||o.className!=='probe'){o=document.createElement('div');o.className='probe';s.after(o)}
 const l=document.createElementNS('http://www.w3.org/2000/svg','line');l.setAttribute('stroke','var(--ink)');l.setAttribute('opacity','.55');l.setAttribute('y1',T);l.setAttribute('y2',B);l.setAttribute('visibility','hidden');s.append(l);s.style.touchAction='pan-y';
 const go=e=>{const x=e.clientX-s.getBoundingClientRect().left;if(x<L||x>R)return;l.setAttribute('x1',x);l.setAttribute('x2',x);l.setAttribute('visibility','visible');o.textContent=say(inv(x),e.clientY-s.getBoundingClientRect().top)};s.onpointermove=go;s.onpointerdown=go;s.onpointerleave=e=>{if(e.pointerType!=='touch'){l.setAttribute('visibility','hidden');o.textContent=''}}};
const below=(x,dx,z)=>{let a=0,t=0;z.forEach((v,i)=>{t+=v;const q=Math.min(1,Math.max(0,(x-i*dx)/dx+.5));a+=v*q});return Math.round(100*a/t)};
const {Q} = JSON.parse(document.getElementById('data').textContent);
const base=(s,H,tx,X,Y0,L,W)=>tx.map(v=>`<line x1="${X(v)}" x2="${X(v)}" y1="${Y0}" y2="${Y0+4}" stroke="var(--muted)"/><text x="${X(v)}" y="${Y0+17}" text-anchor="middle">${v}</text>`).join('');
const put=(s,W,H,h)=>{s.setAttribute('height',H);s.setAttribute('viewBox',`0 0 ${W} ${H}`);s.innerHTML=h};
// posterior densities of the lengthscale in km; one value per method is a line
const dens=(id,C,V=[],M=680,NAME={})=>{const s=el(id);if(!s)return;const W=s.clientWidth,H=220,X=v=>8+v/M*(W-16),Y0=H-34,m=Math.max(...C.map(c=>Math.max(...c[1]))),Y=v=>Y0-v/m*(Y0-14);
 let h=`<line x1="8" x2="${W-8}" y1="${Y0}" y2="${Y0}" stroke="var(--rule)"/>`+base(s,H,(W<330?[0,200,400,600]:[0,100,200,300,400,500,600]).filter(v=>v<M),X,Y0);
 for(const [c,z] of C){const y=z.slice(0,Math.floor((M-Q.x0)/Q.dx)+1);const p=y.map((v,i)=>`${X(Q.x0+i*Q.dx).toFixed(1)},${Y(v).toFixed(1)}`).join('L');h+=`<path d="M${X(Q.x0)},${Y0}L${p}L${X(M)},${Y0}Z" fill="var(${c})" opacity=".1"/><path d="M${p}" fill="none" stroke="var(${c})" stroke-width="2"/>`}
 for(const [c,v,d] of V)h+=`<line x1="${X(v)}" x2="${X(v)}" y1="8" y2="${Y0}" stroke="var(${c})" stroke-width="2"${d?' stroke-dasharray="5 4"':''}/>`;
 put(s,W,H,h+`<text x="${W/2}" y="${H-2}" text-anchor="middle">lengthscale, km</text>`);
 probe(s,8,W-8,8,Y0,x=>(x-8)/(W-16)*M,x=>`Chance that the lengthscale is below ${Math.round(x)} km: `+C.map(([c,z])=>`${NAME[c]} ${below(x-Q.x0,Q.dx,z)} %`).join(' · '))};
const pair=()=>{const s=el('p-pair');if(!s)return;const W=s.clientWidth,H=220,L=34,Y0=H-34,lg=Math.log,x=[lg(1.2),lg(8)],y=[lg(.12),lg(6)],X=u=>L+(u-x[0])/(x[1]-x[0])*(W-L-8),Y=u=>Y0-(u-y[0])/(y[1]-y[0])*(Y0-10);
 let h=`<line x1="${L}" x2="${W-8}" y1="${Y0}" y2="${Y0}" stroke="var(--rule)"/><clipPath id="pc"><rect x="${L}" y="4" width="${W-L-8}" height="${Y0-4}"/></clipPath>`+base(s,H,[150,300,600],v=>X(lg(v/100)),Y0);
 for(const v of [.2,.5,1,2,5])h+=`<line x1="${L}" x2="${W-8}" y1="${Y(lg(v))}" y2="${Y(lg(v))}" stroke="var(--rule)"/><text x="${L-6}" y="${Y(lg(v))+4}" text-anchor="end">${v}</text>`;
 h+='<g clip-path="url(#pc)">'+Q.pts.map(p=>`<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="1.6" fill="var(--f2)" opacity=".55"/>`).join('');
 for(const [k,c] of [['g_mf','--f4'],['g_fr','--f3']]){const g=Q[k],p=[];for(let i=0;i<=72;i++){const a=i*Math.PI/36,u=2.448*Math.cos(a),w=2.448*Math.sin(a);p.push(X(g.m[0]+g.L[0][0]*u).toFixed(1)+','+Y(g.m[1]+g.L[1][0]*u+g.L[1][1]*w).toFixed(1))}h+=`<path d="M${p.join('L')}Z" fill="none" stroke="var(${c})" stroke-width="2.5"/>`}
 put(s,W,H,h+`</g><text x="${(L+W)/2}" y="${H-2}" text-anchor="middle">lengthscale, km (log scale)</text><text x="${L+4}" y="14">variance σ²</text>`);
 probe(s,L,W-8,4,Y0,x=>x,(x,y)=>{let b=0,d=1e9;for(const p of Q.pts){const e=(X(p[0])-x)**2+(Y(p[1])-y)**2;if(e<d){d=e;b=p}}return `Nearest NUTS draw: lengthscale ${Math.round(100*Math.exp(b[0]))} km, variance ${Math.exp(b[1]).toFixed(2)}`})};
const corr=()=>{const s=el('p-corr');if(!s)return;const W=s.clientWidth,H=230,L=34,Y0=H-34,M=600,X=d=>L+d/M*(W-L-16),Y=v=>Y0-v*(Y0-24),k=r=>(1+5**.5*r+5*r*r/3)*Math.exp(-(5**.5)*r);
 const c=l=>'M'+Array.from({length:61},(_,i)=>X(i*10).toFixed(1)+','+Y(k(i*10/l)).toFixed(1)).join('L');let h=base(s,H,W<500?[0,200,400,600]:[0,100,200,300,400,500,600],X,Y0);
 for(const v of [0,.5,1])h+=`<line x1="${L}" x2="${W-10}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text x="${L-6}" y="${Y(v)+4}" text-anchor="end">${v}</text>`;
 for(let i=0;i<Q.pts.length;i+=10)h+=`<path d="${c(100*Math.exp(Q.pts[i][0]))}" fill="none" stroke="var(--f2)" stroke-width="1" opacity=".35"/>`;
 h+=`<path d="${c(293)}" fill="none" stroke="var(--f2)" stroke-width="3"/>`;
 for(const [d,n] of [[17,W<500?'17 km':'17 km, median'],[182,W<500?'182 km':'182 km, largest']])h+=`<line x1="${X(d)}" x2="${X(d)}" y1="18" y2="${Y0}" stroke="var(--f1)" stroke-width="1.5" stroke-dasharray="4 3"/><text x="${X(d)-(d<20?4:0)}" y="12">${n}</text>`;
 put(s,W,H,h+`<text x="${(L+W)/2}" y="${H-2}" text-anchor="middle">distance between two places, km</text>`);
 probe(s,L,W-16,18,Y0,x=>(x-L)/(W-L-16)*M,x=>{const a=Q.pts.map(p=>k(x/(100*Math.exp(p[0])))).sort((p,q)=>p-q),q=u=>a[Math.round(u*(a.length-1))].toFixed(2);return `${Math.round(x)} km apart: correlation ${k(x/293).toFixed(2)} at the median lengthscale, and 90 % of the draws say ${q(.05)} to ${q(.95)}`})};
const post=()=>{corr();const m=Q.mean,r=Q.rain,a=Q.all;dens('p-mean',[['--f4',m.mf],['--f3',m.fr],['--f2',m.nuts]],[['--f1',m.ml2],['--ink',m.map,1]],680,{'--f4':'mean-field VI','--f3':'full-rank VI','--f2':'NUTS'});pair();
 dens('p-rain',[['--f3',r.fr],['--f4',r.lap],['--f2',r.joint]],[['--f1',r.ml2]],420,{'--f3':'Laplace, full-rank VI','--f4':'Laplace, NUTS','--f2':'joint NUTS'});dens('p-all',[['--f1',a.mean],['--f4',a.rain],['--f3',a.heavy],['--f2',a.hot]],[],680,{'--f1':'mean highs','--f4':'rain or not','--f3':'heavy-rain days','--f2':'hottest reading'})};
new ResizeObserver(post).observe(document.querySelector('.ex-b'));post();
}
