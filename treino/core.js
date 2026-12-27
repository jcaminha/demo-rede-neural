// ---- núcleo: rasterização e rede (também testado fora do navegador) ----
const CLASSES=["gato","cachorro","coelho","peixe","pássaro","borboleta"];
const SIZES=[784,128,64,6];
// Mesma preparação dos dados de treino: centraliza o desenho, ajusta a escala
// para que o maior lado meça 256 e desenha com traço de 16 em uma área de 304, reduzida a 28x28.
function rasterize(strokes){
  const out=new Float32Array(784);
  let x0=1/0,y0=1/0,x1=-1/0,y1=-1/0;
  for(const s of strokes)for(const [x,y] of s){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}
  if(x0===1/0)return out;
  const span=Math.max(x1-x0,y1-y0,1e-6), k=255/span*28/304, cx=(x0+x1)/2, cy=(y0+y1)/2, r=8*28/304, S=4;
  const hit=new Uint8Array(784*S*S);
  const seg=(a,b)=>{
    const ax=(a[0]-cx)*k+14, ay=(a[1]-cy)*k+14, bx=(b[0]-cx)*k+14, by=(b[1]-cy)*k+14;
    const dx=bx-ax, dy=by-ay, L=dx*dx+dy*dy, n=28*S;
    const lo=v=>Math.max(0,Math.floor((v-r)*S)), hi=v=>Math.min(n-1,Math.ceil((v+r)*S));
    for(let j=lo(Math.min(ay,by));j<=hi(Math.max(ay,by));j++)for(let i=lo(Math.min(ax,bx));i<=hi(Math.max(ax,bx));i++){
      const px=(i+.5)/S, py=(j+.5)/S, t=L?Math.max(0,Math.min(1,((px-ax)*dx+(py-ay)*dy)/L)):0;
      if((px-ax-t*dx)**2+(py-ay-t*dy)**2<=r*r)hit[j*n+i]=1;
    }};
  for(const s of strokes){ if(s.length===1)seg(s[0],s[0]); for(let i=1;i<s.length;i++)seg(s[i-1],s[i]); }
  for(let j=0;j<28*S;j++)for(let i=0;i<28*S;i++)out[(j/S|0)*28+(i/S|0)]+=hit[j*28*S+i]/(S*S);
  return out;
}
// Pesos: int8 por matriz (escala própria) seguidos dos vieses em float32.
function decodeModel(b64,scales){
  const bin=atob(b64), u=new Uint8Array(bin.length); for(let i=0;i<u.length;i++)u[i]=bin.charCodeAt(i);
  let p=0; const W=[],B=[];
  for(let l=0;l<3;l++){const n=SIZES[l]*SIZES[l+1], q=new Int8Array(u.buffer,p,n); W.push(Float32Array.from(q,v=>v*scales[l])); p+=n}
  for(let l=0;l<3;l++){const n=SIZES[l+1]; B.push(new Float32Array(u.buffer.slice(p,p+4*n))); p+=4*n}
  return {W,B};
}
function forward(m,x){
  const A=[x],Z=[null];
  for(let l=0;l<3;l++){
    const ni=SIZES[l],no=SIZES[l+1],z=Float32Array.from(m.B[l]),a=A[l],w=m.W[l];
    for(let i=0;i<ni;i++)if(a[i]!==0)for(let j=0;j<no;j++)z[j]+=a[i]*w[i*no+j];
    Z.push(z); A.push(l<2?z.map(v=>Math.max(0,v)):z);
  }
  const mx=Math.max(...Z[3]), e=Array.from(Z[3],v=>Math.exp(v-mx)), s=e.reduce((a,b)=>a+b);
  return {A,Z,P:e.map(v=>v/s)};
}
