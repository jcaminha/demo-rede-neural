# Reduz os pesos a int8, grava model.js e mede a matriz de confusão dessa versão. Rode dentro de treino/.
import numpy as np, base64, json
d=np.load("model.npz"); p=[d[f"arr_{i}"] for i in range(6)]
b=b""; scales=[]; W=[]
for w in p[:3]:
    s=float(np.abs(w).max()/127); q=np.round(w/s).astype(np.int8)
    scales.append(s); W.append(q*np.float32(s)); b+=q.tobytes()
for v in p[3:]: b+=v.astype("<f4").tobytes()
open("model.js","w").write('const SCALES=%s;\nconst MODEL_B64="%s";\n'%(json.dumps(scales),base64.b64encode(b).decode()))
cm=np.zeros((6,6),int)
for i,c in enumerate(["cat","dog","rabbit","fish","bird","butterfly"]):
    x=np.fromfile(f"dados/{c}.npy",np.uint8,offset=80).reshape(-1,784)[65000:].astype(np.float32)/255
    for k in range(3):
        x=x@W[k]+p[3+k]
        if k<2: x=np.maximum(x,0)
    cm[i]=np.bincount(x.argmax(1),minlength=6)
m=json.load(open("metrics.json")); m["cm_int8"]=cm.tolist(); json.dump(m,open("metrics.json","w"))
print("acerto int8:",np.trace(cm)/cm.sum())
