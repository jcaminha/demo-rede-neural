// Mede o acerto do código da página nos traços originais e escolhe os exemplos (rode dentro de treino/).
const fs=require('fs');
const f=new Function(fs.readFileSync('model.js')+fs.readFileSync('core.js')+';return {rasterize,forward,m:decodeModel(MODEL_B64,SCALES)}')();
let ok=0,n=0;const ex={};
["cat","dog","rabbit","fish","bird","butterfly"].forEach((c,ci)=>{
 let o=0,k=0,best=0;
 for(const line of fs.readFileSync(`dados/${c}.nd`,'utf8').split('\n').slice(1,1501)){ if(!line)continue;
  const d=JSON.parse(line).drawing.map(s=>s[0].map((x,i)=>[x,s[1][i]]));
  const r=f.forward(f.m,f.rasterize(d)); k++; if(r.P.indexOf(Math.max(...r.P))===ci)o++;
  const pts=d.flat().length; if(r.P[ci]>best&&pts>35&&pts<90){best=r.P[ci];ex[c]=d}
 } console.log(c,(o/k).toFixed(3),k); ok+=o;n+=k});
console.log('total',(ok/n).toFixed(4));
fs.writeFileSync('examples.json',JSON.stringify(ex));
