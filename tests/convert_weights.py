"""Convert the official NeDO checkpoint (.pt) to a non-executable .npz (run offline, never inside Blender)."""
import json, sys, hashlib
import numpy as np, torch
src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=True)
arrays = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in ck["network"].items()}
arrays["__config__"] = np.frombuffer(json.dumps(ck["config"]["network"]).encode(), dtype=np.uint8)
np.savez(dst, **arrays)
print("params", sum(v.size for k, v in arrays.items() if k != "__config__"))
print("sha256 src", hashlib.sha256(open(src, "rb").read()).hexdigest())
