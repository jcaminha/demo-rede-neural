# Junta página, código e pesos em ../index.html. Rode dentro de treino/.
import json
cm=json.load(open("metrics.json"))["cm_int8"]; ex=json.load(open("examples.json"))
acc=sum(cm[i][i] for i in range(6))/sum(map(sum,cm))*100
h=open("page.html",encoding="utf-8").read()
for k,v in {"@@MODEL@@":open("model.js").read(),"@@CORE@@":open("core.js",encoding="utf-8").read(),
            "@@EX@@":json.dumps([ex[c] for c in ["cat","dog","rabbit","fish","bird","butterfly"]],separators=(",",":")),
            "@@CM@@":json.dumps(cm),"@@ACC@@":str(round(acc))}.items(): h=h.replace(k,v)
open("../index.html","w",encoding="utf-8").write(h)
