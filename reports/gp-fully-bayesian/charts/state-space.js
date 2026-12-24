// The small charts of the state-space page, as the page draws them. draw_state_space.py gives the numbers.
{
const {D} = JSON.parse(document.getElementById('data').textContent);
const el=i=>document.getElementById(i)||Object.defineProperty(document.createElementNS('http://www.w3.org/2000/svg','svg'),'clientWidth',{value:340});
const line=(p,c,w,x='')=>`<path d="M${p.map(q=>q.map(v=>v.toFixed(1)).join()).join('L')}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linejoin="round" ${x}/>`;
const txt=(x,y,s,a='middle')=>`<text x="${x}" y="${y}" text-anchor="${a}">${s}</text>`;
const grid=(x0,x1,y)=>`<line x1="${x0}" x2="${x1}" y1="${y}" y2="${y}" stroke="var(--rule)"/>`;
const put=(s,W,H,h)=>{s.setAttribute('height',H);s.setAttribute('viewBox',`0 0 ${W} ${H}`);s.innerHTML=h};
const fmt=v=>String(v).replace('-','−');
// posterior densities on one axis; one value is a line
const dens=(id,x,C,V,ticks,unit,shade,NAME,dig=0)=>{const s=el(id),W=s.clientWidth,H=210,Y0=H-34,x0=x[0],x1=x[x.length-1],X=v=>8+(v-x0)/(x1-x0)*(W-16),m=Math.max(...C.map(c=>Math.max(...c[1]))),Y=v=>Y0-v/m*(Y0-14);
 let h=shade?`<rect x="${X(x0)}" y="8" width="${X(shade)-X(x0)}" height="${Y0-8}" fill="var(--panel)"/>`+txt(X(shade)-3,20,W<330?'':'','end'):'';h+=grid(8,W-8,Y0);for(const [v,l] of ticks)h+=`<line x1="${X(v)}" x2="${X(v)}" y1="${Y0}" y2="${Y0+4}" stroke="var(--muted)"/>`+txt(X(v),Y0+17,l);
 for(const [c,z] of C){const p=z.map((v,i)=>[X(x[i]),Y(v)]);h+=line([[X(x0),Y0],...p,[X(x1),Y0]],'none',0).replace('fill="none"',`fill="var(${c})" opacity=".1"`)+line(p,`var(${c})`,2)}
 for(const [c,v,d] of V)h+=`<line x1="${X(v)}" x2="${X(v)}" y1="8" y2="${Y0}" stroke="var(${c})" stroke-width="2"${d?' stroke-dasharray="5 4"':''}/>`;
 put(s,W,H,h+txt(W/2,H-2,unit));
 probe(s,8,W-8,8,Y0,u=>x0+(u-8)/(W-16)*(x1-x0),u=>`Chance of less than ${u.toFixed(dig)} ${unit.split(', ')[1]}: `+(C.length>3?'window: ':'')+C.map(([c,z],i)=>(i===3?'whole record: ':'')+`${NAME[c]} ${below(u-x0,x[1]-x[0],z)} %`).join(' · '))};
const probe=(s,L,R,T,B,inv,say)=>{let o=s.nextElementSibling;if(!o||o.className!=='probe'){o=document.createElement('div');o.className='probe';s.after(o)}
 const l=document.createElementNS('http://www.w3.org/2000/svg','line');l.setAttribute('stroke','var(--ink)');l.setAttribute('opacity','.55');l.setAttribute('y1',T);l.setAttribute('y2',B);l.setAttribute('visibility','hidden');s.append(l);s.style.touchAction='pan-y';
 const go=e=>{const x=e.clientX-s.getBoundingClientRect().left;if(x<L||x>R)return;l.setAttribute('x1',x);l.setAttribute('x2',x);l.setAttribute('visibility','visible');o.textContent=say(inv(x),e.clientY-s.getBoundingClientRect().top)};s.onpointermove=go;s.onpointerdown=go;s.onpointerleave=e=>{if(e.pointerType!=='touch'){l.setAttribute('visibility','hidden');o.textContent=''}}};
const below=(x,dx,z)=>{let a=0,t=0;z.forEach((v,i)=>{t+=v;const q=Math.min(1,Math.max(0,(x-i*dx)/dx+.5));a+=v*q});return Math.round(100*a/t)};
const VI={'--f4':'mean-field VI','--f3':'full-rank VI','--f2':'NUTS'},SP={'--f3':'joint NUTS','--f2':'Laplace'};
const draw=()=>{const q=D.post,ge=Array.from({length:77},(_,i)=>20+5*i),gp=Array.from({length:81},(_,i)=>.98+.0005*i);
 dens('p-ell',ge,[['--f4',q.ell.mf],['--f3',q.ell.fr]],[['--f1',q.ml2[0]]],[100,200,300].map(v=>[v,v]),'lengthscale, years',45.3,VI);
 dens('p-per',gp,[['--f4',q.per.mf],['--f3',q.per.fr]],[['--f1',q.ml2[1]],['--ink',1,1]],[[.985,'0.985'],[1,'1'],[1.015,'1.015']],'period, years',0,VI,4);
 const e=Array.from({length:111},(_,i)=>2.6+.02*i),g=Array.from({length:130},(_,i)=>.02*(i+1)),P=D.tpost,K=k=>[['--f4',P[k].mf],['--f3',P[k].fr],['--f2',P[k].nuts],['--f4',P[k].Fmf],['--f3',P[k].Ffr]];
 dens('p-fast',e,K('ell'),[['--f1',P.ml[0]],['--f1',P.best[0],1]],[3,3.5,4,4.5].map(v=>[v,v]),'lengthscale of the quick piece, days',0,VI,2);
 dens('p-slow',g,K('slow'),[['--f1',P.ml[1]],['--f1',P.best[1],1]],[0,.5,1,1.5,2,2.5].map(v=>[Math.max(v,.02),v]),'size of the slow piece, Sv',0,VI,2);
 const R=D.rpost,A=Array.from({length:135},(_,i)=>.6+.1*i),B=Array.from({length:117},(_,i)=>.3+.075*i);
 dens('p-rell',A,[['--f3',R.ell.joint],['--f2',R.ell.lap]],[['--f1',R.best[0],1]],[2,4,6,8,10,12].map(v=>[v,v]),'lengthscale of a spell, days',0,SP,1);
 dens('p-rsd',B,[['--f3',R.sd.joint],['--f2',R.sd.lap]],[['--f1',R.best[1],1]],[2,4,6,8].map(v=>[v,v]),'size of the swings, log-odds',0,SP,1)};
new ResizeObserver(draw).observe(document.querySelector('.ex-b'));draw();
}
