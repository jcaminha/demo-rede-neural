# Treina a rede em NumPy. Rode dentro de treino/: python3 train.py 60
import numpy as np, json, time, sys
rng=np.random.default_rng(7)
C=["cat","dog","rabbit","fish","bird","butterfly"]
raw=[np.fromfile(f"dados/{c}.npy",np.uint8,offset=80).reshape(-1,784) for c in C]
def split(a,b): return np.concatenate([r[a:b] for r in raw]), np.repeat(np.arange(6),b-a)
Xtr,Ytr=split(0,60000); Xva,Yva=split(60000,65000); Xte,Yte=split(65000,70000)
sizes=[784,128,64,6]
W=[(rng.standard_normal((a,b))*np.sqrt(2/a)).astype(np.float32) for a,b in zip(sizes,sizes[1:])]
B=[np.zeros(b,np.float32) for b in sizes[1:]]
def fwd(X):
    A=[X]
    for i in range(3):
        z=A[-1]@W[i]+B[i]; A.append(np.maximum(z,0) if i<2 else z)
    return A
def pred(X): return np.concatenate([fwd(X[i:i+5000].astype(np.float32)/255)[-1].argmax(1) for i in range(0,len(X),5000)])
P=W+B; M=[np.zeros_like(p) for p in P]; V=[np.zeros_like(p) for p in P]; t=0
EP=int(sys.argv[1]); bs=256; N=len(Xtr); T=EP*(N//bs); hist=[]
for ep in range(EP):
    t0=time.time(); o=rng.permutation(N); ls=0
    for k in range(N//bs):
        ix=np.sort(o[k*bs:(k+1)*bs]); x=Xtr[ix].reshape(-1,28,28); y=Ytr[ix]
        x=np.roll(x,(int(rng.integers(-1,2)),int(rng.integers(-1,2))),(1,2))
        if rng.random()<.5: x=x[:,:,::-1]
        A=fwd(x.reshape(-1,784).astype(np.float32)/255)
        z=A[3]-A[3].max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True)
        ls+=-np.log(p[np.arange(bs),y]+1e-9).mean()
        d=p; d[np.arange(bs),y]-=1; d/=bs; gW=[0]*3; gB=[0]*3
        for i in (2,1,0):
            gW[i]=A[i].T@d; gB[i]=d.sum(0)
            if i: d=(d@W[i].T)*(A[i]>0)
        t+=1; lr=1.5e-3*.5*(1+np.cos(np.pi*t/T))+1e-6
        for j,(q,g) in enumerate(zip(P,gW+gB)):
            M[j]*=.9; M[j]+=.1*g; V[j]*=.999; V[j]+=.001*g*g
            q-=(lr*(M[j]/(1-.9**t))/(np.sqrt(V[j]/(1-.999**t))+1e-8)).astype(np.float32)
            if j<3: q*=1-lr*.01
    va=(pred(Xva)==Yva).mean(); hist.append([round(float(ls/(N//bs)),4),round(float(va),4)])
    print(ep+1,hist[-1],round(time.time()-t0,1),flush=True)
pt=pred(Xte); cm=np.zeros((6,6),int); np.add.at(cm,(Yte,pt),1)
print("test",(pt==Yte).mean()); print(cm)
np.savez("model.npz",*W,*B)
json.dump({"hist":hist,"test":float((pt==Yte).mean()),"cm":cm.tolist()},open("metrics.json","w"))
