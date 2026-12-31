const t=require('./dl/tj/package/dist/topojson-client.js'),w=JSON.parse(require('fs').readFileSync('dl/wa/package/countries-10m.json'));
const f=t.feature(w,w.objects.countries.geometries.find(g=>g.id=='724'));
const K=6371*Math.PI/180,c=Math.cos(40*Math.PI/180);
const R=f.geometry.coordinates.map(p=>p[0]).filter(r=>r[0][1]>35.9&&r[0][0]>-10).map(r=>r.map(([x,y])=>[x*K*c,y*K]));
const area=r=>Math.abs(r.reduce((s,p,i)=>{const q=r[(i+1)%r.length];return s+p[0]*q[1]-q[0]*p[1]},0)/2);
const dp=(p,e)=>{if(p.length<3)return p;let m=0,k=0;const [a,b]=[p[0],p[p.length-1]],L=Math.hypot(b[0]-a[0],b[1]-a[1])||1e-9;for(let i=1;i<p.length-1;i++){const d=L<1e-6?Math.hypot(p[i][0]-a[0],p[i][1]-a[1]):Math.abs((b[0]-a[0])*(a[1]-p[i][1])-(a[0]-p[i][0])*(b[1]-a[1]))/L;if(d>m){m=d;k=i}}return m>e?[...dp(p.slice(0,k+1),e).slice(0,-1),...dp(p.slice(k),e)]:[a,b]};
const S=R.filter(r=>area(r)>60).map(r=>{const h=r.length>>1;return [...dp(r.slice(0,h+1),2.5).slice(0,-1),...dp(r.slice(h),2.5)].map(p=>p.map(v=>Math.round(v)))});
require('fs').writeFileSync('outline.json',JSON.stringify(S));console.log(S.map(s=>s.length),JSON.stringify(S).length);
