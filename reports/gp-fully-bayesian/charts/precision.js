// The small charts of the precision page, as the page draws them. draw_precision.py gives the numbers.
{
const {D, Q} = JSON.parse(document.getElementById('data').textContent);
const A='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_',IX={};[...A].forEach((c,i)=>IX[c]=i);
const el=i=>document.getElementById(i)||Object.defineProperty(document.createElementNS('http://www.w3.org/2000/svg','svg'),'clientWidth',{value:340}),css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const rgb=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16)),mix=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t),hex=c=>`rgb(${c.map(v=>Math.round(v)).join()})`;
const ramp=v=>{const p=rgb(css('--panel')),k=rgb(css('--ink')),c=rgb(css(v));return t=>t<.6?mix(mix(p,c,.12),c,t/.6):mix(c,mix(c,k,.62),(t-.6)/.4)};
const two=()=>{const p=rgb(css('--panel')),a=rgb(css('--f4')),b=rgb(css('--f1'));return t=>t<.5?mix(p,a,1-2*t):mix(p,b,2*t-1)};
const minus=v=>String(v).replace('-','−');
const put=(s,W,H,h)=>{s.setAttribute('height',H);s.setAttribute('viewBox',`0 0 ${W} ${H}`);s.innerHTML=h};
const bar=(id,W,y,lo,hi,t,u,col)=>{const w=Math.min(W-90,190),P=v=>6+(v-lo)/(hi-lo)*w;return `<defs><linearGradient id="g-${id}">${[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1].map(q=>`<stop offset="${q}" stop-color="${hex(col(q))}"/>`).join('')}</linearGradient></defs><rect x="6" y="${y}" width="${w}" height="7" rx="2" fill="url(#g-${id})"/>`+t.map(v=>`<text x="${P(v)}" y="${y+21}" text-anchor="${P(v)<14?'start':'middle'}">${minus(v)}</text>`).join('')+`<text x="${w+13}" y="${y+8}">${u}</text>`};
// a grid of cells, first row at the bottom (or at the top), painted one pixel per cell
const paint=(nx,ny,at,top)=>{const c=document.createElement('canvas');c.width=nx;c.height=ny;const x=c.getContext('2d'),I=x.createImageData(nx,ny);for(let i=0;i<ny;i++)for(let j=0;j<nx;j++){const v=at(i,j);if(!v)continue;const o=4*((top?i:ny-1-i)*nx+j);I.data[o]=v[0];I.data[o+1]=v[1];I.data[o+2]=v[2];I.data[o+3]=255}x.putImageData(I,0,0);return c.toDataURL()};
const lut=col=>Array.from({length:64},(_,i)=>col(i/63).map(Math.round));
const probe=(s,L,R,T,B,inv,say)=>{let o=s.nextElementSibling;if(!o||o.className!=='probe'){o=document.createElement('div');o.className='probe';s.after(o)}
 const l=document.createElementNS('http://www.w3.org/2000/svg','line');l.setAttribute('stroke','var(--ink)');l.setAttribute('opacity','.55');l.setAttribute('y1',T);l.setAttribute('y2',B);l.setAttribute('visibility','hidden');s.append(l);s.style.touchAction='pan-y';
 const go=e=>{const x=e.clientX-s.getBoundingClientRect().left;if(x<L||x>R)return;l.setAttribute('x1',x);l.setAttribute('x2',x);l.setAttribute('visibility','visible');o.textContent=say(inv(x),e.clientY-s.getBoundingClientRect().top)};s.onpointermove=go;s.onpointerdown=go;s.onpointerleave=e=>{if(e.pointerType!=='touch'){l.setAttribute('visibility','hidden');o.textContent=''}}};
const below=(x,dx,z)=>{let a=0,t=0;z.forEach((v,i)=>{t+=v;const q=Math.min(1,Math.max(0,(x-i*dx)/dx+.5));a+=v*q});return Math.round(100*a/t)};
// --- one row of the covariance and of the precision
const row=()=>{let s=el('r-cov');if(!s)return;let W=Math.min(s.clientWidth,340),c=W/31,col=ramp('--f4'),L=lut(col);put(s,s.clientWidth,W+34,`<image href="${paint(31,31,(i,j)=>L[IX[D.row.cov.s[j*31+i]]])}" width="${W}" height="${W}" style="image-rendering:pixelated"/><rect x=".5" y=".5" width="${W-1}" height="${W-1}" fill="none" stroke="var(--muted)"/>`+bar('r-cov',W,W+8,0,1,[0,.5,1],'correlation',col));
 const cell=(s,get)=>probe(s,0,W,0,W,x=>x,(x,y)=>{const a=Math.min(30,Math.floor(x/c)),b=30-Math.min(30,Math.max(0,Math.floor(y/c))),E=(a-15)*10,N=(b-15)*10;return `${Math.abs(E)} km ${E<0?'west':'east'}, ${Math.abs(N)} km ${N<0?'south':'north'}: ${get(a,b)}`});
 cell(s,(a,b)=>`correlation ${(IX[D.row.cov.s[a*31+b]]/63).toFixed(2)}`);
 s=el('r-q');W=Math.min(s.clientWidth,340);c=W/31;put(s,s.clientWidth,W+34,`<rect x=".5" y=".5" width="${W-1}" height="${W-1}" fill="none" stroke="var(--muted)"/>`+D.row.q.map(([a,b,v])=>`<rect x="${a*c+.5}" y="${(30-b)*c+.5}" width="${c-1}" height="${c-1}" fill="var(${v>0?'--f4':'--f1'})" opacity="${.3+.7*Math.min(1,Math.abs(v)*1.6)}"/>`).join('')+`<rect x="6" y="${W+10}" width="9" height="9" fill="var(--f4)"/><text x="20" y="${W+18}">positive</text><rect x="86" y="${W+10}" width="9" height="9" fill="var(--f1)"/><text x="100" y="${W+18}">negative</text>`);
 cell(s,(a,b)=>{const h=D.row.q.find(v=>v[0]===a&&v[1]===b);return h?`entry ${minus(h[2])}, relative to the diagonal`:'exactly zero'})};
// --- posterior densities of the range
const ticks=(v,X,Y0)=>v.map(t=>`<line x1="${X(t)}" x2="${X(t)}" y1="${Y0}" y2="${Y0+4}" stroke="var(--muted)"/><text x="${X(t)}" y="${Y0+17}" text-anchor="${t===v[v.length-1]&&t%300==0||t===700?'end':'middle'}">${t}</text>`).join('');
const NAME={'--f4':'mean-field VI','--f3':'full-rank VI','--f2':'NUTS','--f1':'INLA','--muted':'joint NUTS'};
const dens=(id,C,M,tk)=>{const s=el(id);if(!s)return;const W=s.clientWidth,H=230,X=v=>8+v/M*(W-16),Y0=H-34,n=Math.floor(M/Q.dx)+1,m=Math.max(...C.map(c=>Math.max(...c[1]))),Y=v=>Y0-v/m*(Y0-14);
 let h=`<line x1="8" x2="${W-8}" y1="${Y0}" y2="${Y0}" stroke="var(--rule)"/>`+ticks(tk,X,Y0);for(const [c,z] of C){const p=z.slice(0,n).map((v,i)=>`${X(i*Q.dx).toFixed(1)},${Y(v).toFixed(1)}`).join('L');h+=`<path d="M${p}L${X((n-1)*Q.dx)},${Y0}Z" fill="var(${c})" opacity=".08"/><path d="M${p}" fill="none" stroke="var(${c})" stroke-width="2"/>`}
 put(s,W,H,h+`<text x="${W/2}" y="${H-2}" text-anchor="middle">range, km</text>`);
 probe(s,8,W-8,10,Y0,x=>(x-8)/(W-16)*M,x=>`Chance that the range is below ${Math.round(x)} km: `+C.map(([c,z])=>`${NAME[c]} ${below(x,Q.dx,z)} %`).join(' · '))};
const pair=()=>{const s=el('p-pair');if(!s)return;const W=s.clientWidth,H=230,L=30,Y0=H-34,X=v=>L+(v-60)/220*(W-L-8),Y=v=>Y0-(v-1)/3.4*(Y0-10);let h=`<defs><clipPath id="cp"><rect x="${L}" y="6" width="${W-L-6}" height="${Y0-6}"/></clipPath></defs>`+ticks([100,150,200,250],X,Y0);
 for(const v of [1,2,3,4])h+=`<line x1="${L}" x2="${W-6}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/><text x="${L-6}" y="${Y(v)+4}" text-anchor="end">${v}</text>`;h+='<g clip-path="url(#cp)">';
 for(const [k,c] of [['nuts','--f2'],['fr','--f3'],['mf','--f4']])h+=Q.pairs[k].map(p=>`<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="1.9" fill="var(${c})" opacity=".55"/>`).join('');
 h+=Q.ccd.map(p=>`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="5" fill="none" stroke="var(--f1)" stroke-width="2"><title>${p[0]} km, ${p[1]} °C, weight ${p[2]}</title></circle>`).join('')+'</g>';put(s,W,H,h+`<text x="${(L+W)/2}" y="${H-2}" text-anchor="middle">range, km (up: field size, °C)</text>`);
 probe(s,L,W-6,6,Y0,x=>60+(x-L)/(W-L-8)*220,(x,y)=>{let b=null,d=1e9;for(const [n,P] of [['NUTS',Q.pairs.nuts],['full-rank VI',Q.pairs.fr],['mean-field VI',Q.pairs.mf],['INLA setting',Q.ccd]])for(const p of P){const e=(X(p[0])-X(x))**2+(Y(p[1])-y)**2;if(e<d){d=e;b=[n,p]}}return `Nearest: ${b[0]}, range ${b[1][0]} km, field size ${b[1][1]} °C`+(b[1][2]?`, weight ${b[1][2]}`:'')})};
const co2=()=>{const s=el('p-co2');if(!s)return;const q=Q.co2,n=q.y.length,W=s.clientWidth,H=250,L=36,Y0=H-34,X=i=>L+i/(n-1)*(W-L-10),Y=v=>10+(12-v)/28*(Y0-10);let h='';
 for(const v of [10,0,-10])h+=`<line x1="${L}" x2="${W-10}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(${v?'--rule':'--ink'})"/><text x="${L-6}" y="${Y(v)+4}" text-anchor="end">${minus(v)}</text>`;
 const yr=t=>(t-2003.58)*12/3;h+=[2005,2010,2015].map(t=>`<line x1="${X(yr(t))}" x2="${X(yr(t))}" y1="${Y0}" y2="${Y0+4}" stroke="var(--muted)"/><text x="${X(yr(t))}" y="${Y0+17}" text-anchor="middle">${t}</text>`).join('');
 for(const [m,d,c] of [['m','sd','--f2'],['eb','ebsd','--f1']]){const e=q[m].map((v,i)=>v-q.y[i]),b=q[d].map(v=>1.645*v),p=f=>e.map((v,i)=>X(i).toFixed(1)+','+Y(f(v,i)).toFixed(1));h+=`<path d="M${p((v,i)=>v+b[i]).join('L')}L${p((v,i)=>v-b[i]).reverse().join('L')}Z" fill="var(${c})" opacity=".13"/><path d="M${p(v=>v).join('L')}" fill="none" stroke="var(${c})" stroke-width="${c==="--f2"?5:2}"/>`}
 put(s,W,H,h+`<text x="${(L+W)/2}" y="${H-2}" text-anchor="middle">year (up: forecast minus observed, ppm)</text>`);
 probe(s,L,W-10,10,Y0,x=>Math.min(n-1,Math.max(0,Math.round((x-L)/(W-L-10)*(n-1)))),i=>{const f=(m,d)=>`${minus((q[m][i]-q.y[i]).toFixed(1))} ± ${(1.645*q[d][i]).toFixed(1)}`;return `${Math.floor(2003.58+i/4)}: observed ${q.y[i]} ppm · best settings ${f('eb','ebsd')} · average ${f('m','sd')}`})};
const all=()=>{row();const a=Q.sstw,b=Q.wetw;dens('p-sea',[['--f4',a.mf],['--f3',a.fr],['--f2',a.nuts],['--f1',a.inla]],300,[0,100,200,300]);dens('p-rain',[['--f4',b.mf],['--f3',b.fr],['--f2',b.nuts],['--f1',b.inla],['--muted',b.joint]],700,[0,100,200,300,400,500,600,700]);pair();co2()};
new ResizeObserver(all).observe(document.querySelector('.ex-b'));matchMedia('(prefers-color-scheme: dark)').addEventListener('change',all);
new MutationObserver(all).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});all();
}
