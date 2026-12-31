// The small charts of the spectral page, as the page draws them. draw_spectral.py gives the numbers.
{
const {D, Q} = JSON.parse(document.getElementById('data').textContent);
const A='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_',IX={};[...A].forEach((c,i)=>IX[c]=i);
const el=i=>document.getElementById(i)||Object.defineProperty(document.createElementNS('http://www.w3.org/2000/svg','svg'),'clientWidth',{value:340}),css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const rgb=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16)),mix=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t),hex=c=>`rgb(${c.map(v=>Math.round(v)).join()})`;
const ramp=v=>{const p=rgb(css('--panel')),k=rgb(css('--ink')),c=rgb(css(v));return t=>t<.6?mix(mix(p,c,.12),c,t/.6):mix(c,mix(c,k,.62),(t-.6)/.4)};
// two hues around the page colour, going on to darker shades at the ends
const two=()=>{const p=rgb(css('--panel')),k=rgb(css('--ink'));return t=>{const c=rgb(css(t<.5?'--f4':'--f1')),u=Math.abs(2*t-1);return u<.7?mix(p,c,u/.7):mix(c,mix(c,k,.5),(u-.7)/.3)}};
const minus=v=>String(v).replace('-','−'),at=(s,i)=>IX[s[2*i]]*64+IX[s[2*i+1]];
const put=(s,W,H,h)=>{s.setAttribute('height',H);s.setAttribute('viewBox',`0 0 ${W} ${H}`);s.innerHTML=h};
const bar=(id,W,y,lo,hi,t,u,col)=>{const w=Math.min(W-90,190),P=v=>6+(v-lo)/(hi-lo)*w;return `<defs><linearGradient id="g-${id}">${[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1].map(q=>`<stop offset="${q}" stop-color="${hex(col(q))}"/>`).join('')}</linearGradient></defs><rect x="6" y="${y}" width="${w}" height="7" rx="2" fill="url(#g-${id})"/>`+t.map(v=>`<text x="${P(v)}" y="${y+21}" text-anchor="${P(v)<14?'start':'middle'}">${minus(v)}</text>`).join('')+`<text x="${w+13}" y="${y+8}">${u}</text>`};
const probe=(s,L,R,T,B,inv,say)=>{let o=s.nextElementSibling;if(!o||o.className!=='probe'){o=document.createElement('div');o.className='probe';s.after(o)}
 const l=document.createElementNS('http://www.w3.org/2000/svg','line');l.setAttribute('stroke','var(--ink)');l.setAttribute('opacity','.55');l.setAttribute('y1',T);l.setAttribute('y2',B);l.setAttribute('visibility','hidden');s.append(l);s.style.touchAction='pan-y';
 const go=e=>{const x=e.clientX-s.getBoundingClientRect().left;if(x<L||x>R)return;l.setAttribute('x1',x);l.setAttribute('x2',x);l.setAttribute('visibility','visible');o.textContent=say(inv(x),e.clientY-s.getBoundingClientRect().top)};s.onpointermove=go;s.onpointerdown=go;s.onpointerleave=e=>{if(e.pointerType!=='touch'){l.setAttribute('visibility','hidden');o.textContent=''}}};
const below=(x,dx,z)=>{let a=0,t=0;z.forEach((v,i)=>{t+=v;const q=Math.min(1,Math.max(0,(x-i*dx)/dx+.5));a+=v*q});return Math.round(100*a/t)};
const base=(tx,X,Y0)=>tx.map(v=>`<line x1="${X(v)}" x2="${X(v)}" y1="${Y0}" y2="${Y0+4}" stroke="var(--muted)"/><text x="${X(v)}" y="${Y0+17}" text-anchor="middle">${v}</text>`).join('');
const NAME={'--f4':'mean-field VI','--f3':'full-rank VI','--f2':'NUTS','--muted':'every wave'};
const dens=(id,C,V=[],lo=300,M=1800)=>{const s=el(id);if(!s)return;const W=s.clientWidth,H=230,X=v=>8+(v-lo)/(M-lo)*(W-16),Y0=H-34,i0=lo/Q.dx,i1=M/Q.dx+1;let h=`<line x1="8" x2="${W-8}" y1="${Y0}" y2="${Y0}" stroke="var(--rule)"/>`+base(W<330?[500,1000,1500]:[400,800,1200,1600],X,Y0);
 for(const g of [0,1]){const E=C.filter(c=>c[2]===g),m=Math.max(...E.map(c=>Math.max(...c[1])));for(const [c,z] of E){const p=z.slice(i0,i1).map((v,i)=>`${X(lo+i*Q.dx).toFixed(1)},${(Y0-v/m*(Y0-30)).toFixed(1)}`).join('L');h+=`<path d="M${p}" fill="none" stroke="var(${c})" stroke-width="2"/>`}}
 for(const [c,v] of V)h+=`<line x1="${X(v)}" x2="${X(v)}" y1="26" y2="${Y0}" stroke="var(${c})" stroke-width="2"/>`;
 put(s,W,H,h+`<text x="${X(490)}" y="14" text-anchor="middle">north</text><text x="${X(1200)}" y="14" text-anchor="middle">east</text><text x="${W/2}" y="${H-2}" text-anchor="middle">lengthscale, km</text>`);
 probe(s,8,W-8,26,Y0,x=>lo+(x-8)/(W-16)*(M-lo),x=>{const g=x<750?0:1;return `Chance that the lengthscale to the ${g?'east':'north'} is below ${Math.round(x)} km: `+C.filter(c=>c[2]===g).map(([c,z])=>`${NAME[c]} ${below(x,Q.dx,z)} %`).join(' · ')})};
const conv=()=>{const s=el('p-conv');if(!s)return;const W=s.clientWidth,H=230,L=36,Y0=H-34,X=m=>L+Math.log(m/18)/Math.log(968/18)*(W-L-14),Y=v=>12+(6-Math.max(v,-40))/46*(Y0-12);let h=base(W<500?[18,72,242,968]:[18,32,50,72,128,242,392,630,968],X,Y0);
 for(const v of [0,-10,-20,-30,-40])h+=`<line x1="${L}" x2="${W-10}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text x="${L-6}" y="${Y(v)+4}" text-anchor="end">${minus(v)}</text>`;
 h+=`<line x1="${X(242)}" x2="${X(242)}" y1="8" y2="${Y0}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="5 4"/><text x="${X(242)+5}" y="${Y0-8}">what we use</text>`;
 for(const [k,c] of [[2,'--f4'],[1,'--f1']]){const a=Q.conv.filter(p=>p[k]>=-40);h+=`<path d="M${a.map(p=>X(p[0]).toFixed(1)+','+Y(p[k]).toFixed(1)).join('L')}" fill="none" stroke="var(${c})" stroke-width="2"/>`+a.map(p=>`<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[k]).toFixed(1)}" r="3.5" fill="var(${c})"><title>${p[0]} waves: ${p[k]} nats</title></circle>`).join('')}
 put(s,W,H,h+`<text x="${(L+W)/2}" y="${H-2}" text-anchor="middle">number of waves (log scale)</text>`);
 probe(s,L,W-10,8,Y0,x=>18*Math.exp((x-L)/(W-L-14)*Math.log(968/18)),m=>{const p=Q.conv.reduce((a,b)=>Math.abs(Math.log(b[0]/m))<Math.abs(Math.log(a[0]/m))?b:a);return `${p[0]} waves: sea level ${minus(p[1])} nats, rain ${minus(p[2])} nats from the exact score`})};
// one axis of a Matern-5/2 spectrum is a Student-t with 5 degrees of freedom in (frequency x lengthscale)
const spec=()=>{const s=el('p-spec');if(!s)return;const W=s.clientWidth,H=240,L=46,Y0=H-34,a=200,b=20000,X=w=>L+Math.log(w/a)/Math.log(b/a)*(W-L-14),Y=v=>Y0-v*(Y0-24);
 const F=(w,l)=>{const t=Math.atan(2*Math.PI/w*l/Math.sqrt(5)),c=Math.cos(t);return 2/Math.PI*(t+Math.sin(t)*(c+2/3*c**3))};
 const P=l=>'M'+Array.from({length:81},(_,i)=>{const w=a*Math.exp(i/80*Math.log(b/a));return X(w).toFixed(1)+','+Y(F(w,l)).toFixed(1)}).join('L');let h=base(W<500?[300,1000,10000]:[300,500,1000,2000,5000,10000],X,Y0);
 h+=`<rect x="${L}" y="24" width="${X(582)-L}" height="${Y0-24}" fill="var(--muted)" opacity=".13"/>`;
 for(const v of [0,.5,1])h+=`<line x1="${L}" x2="${W-10}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text x="${L-6}" y="${Y(v)+4}" text-anchor="end">${v*100} %</text>`;
 for(const [k,c,m] of [['rells','--f4',641],['ells','--f1',493]]){for(const l of Q[k])h+=`<path d="${P(l)}" fill="none" stroke="var(${c})" stroke-width="1" opacity=".22"/>`;h+=`<path d="${P(m)}" fill="none" stroke="var(${c})" stroke-width="3"/>`}
 put(s,W,H,h+`<text x="${L+2}" y="16">${W<500?'not in the set':'shorter than any wave in the set'}</text><text x="${(L+W)/2}" y="${H-2}" text-anchor="middle">wavelength to the north, km (log scale)</text>`);
 probe(s,L,W-14,24,Y0,x=>a*Math.exp((x-L)/(W-L-14)*Math.log(b/a)),w=>`Waves longer than ${Math.round(w)} km hold ${(100*F(w,493)).toFixed(1)} % of the sea level's variance and ${(100*F(w,641)).toFixed(1)} % of the rain field's`)};
const all=()=>{conv();spec();const G=(n,c)=>[[c,Q.ns[n],0],[c,Q.ew[n],1]];dens('p-mean',[...G('mf','--f4'),...G('fr','--f3'),...G('nuts','--f2')],[['--f1',Q.ml[0]],['--f1',Q.ml[1]]]);dens('p-ex',[['--muted',Q.exns,0],['--muted',Q.exew,1],...G('nuts','--f2')])};
new ResizeObserver(all).observe(document.querySelector('.ex-b'));matchMedia('(prefers-color-scheme: dark)').addEventListener('change',all);
new MutationObserver(all).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});all();
}
