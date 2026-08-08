import time
import torch
from lego3d import shape_gen

t0 = time.time()
print("loading shape pipeline (triggers HF download on first run)...", flush=True)
pipe = shape_gen.load_shape_pipeline()
print(f"loaded in {time.time()-t0:.1f}s", flush=True)
if torch.cuda.is_available():
    print(f"GPU mem allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    print(f"GPU mem reserved:  {torch.cuda.memory_reserved()/1e9:.2f} GB", flush=True)
print("SHAPE_PIPELINE_LOAD_OK", flush=True)
