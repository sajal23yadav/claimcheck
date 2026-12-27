import sys, platform
from pathlib import Path
import numpy as np, onnxruntime as ort
from claimcheck.verify.transformer import TransformerJudge as T, model_dir
from training.data import healthver
P=healthver("test")[:200]; y=np.array([p[2] for p in P]); d=model_dir()
j=T(d); r=j.predict_pairs([(c,s) for c,s,_ in P],16)
print("RESULT",ort.__version__,"default acc",(r.argmax(1)==y).mean().round(3),r[:2].round(2).tolist(),flush=True)
for lvl in ("ORT_DISABLE_ALL","ORT_ENABLE_BASIC","ORT_ENABLE_EXTENDED"):
    o=ort.SessionOptions(); o.graph_optimization_level=getattr(ort.GraphOptimizationLevel,lvl)
    j.session=ort.InferenceSession(str(d/"model.int8.onnx"),o,providers=["CPUExecutionProvider"])
    r=j.predict_pairs([(c,s) for c,s,_ in P],16); print("RESULT",ort.__version__,lvl,(r.argmax(1)==y).mean().round(3),flush=True)
