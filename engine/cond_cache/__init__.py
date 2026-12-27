import os
import torch
from safetensors.torch import save_file, load_file

class SparkSaveConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",),
                             "filename": ("STRING", {"default": "cond"})}}
    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "save"
    CATEGORY = "spark"
    OUTPUT_NODE = True
    def save(self, conditioning, filename):
        out_dir = os.path.join(os.path.dirname(__file__), "saved")
        os.makedirs(out_dir, exist_ok=True)
        tensors = {}
        for i, entry in enumerate(conditioning):
            tensors[f"cond_{i}"] = entry[0].detach().cpu().contiguous()
            if len(entry) > 1 and isinstance(entry[1], dict):
                for k, v in entry[1].items():
                    if torch.is_tensor(v):
                        tensors[f"cond_{i}__{k}"] = v.detach().cpu().contiguous()
        path = os.path.join(out_dir, os.path.basename(filename) + ".safetensors")
        save_file(tensors, path, metadata={"format": "pt"})
        print(f"[SparkSaveConditioning] wrote {path}")
        return (conditioning,)

class SparkLoadConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename": ("STRING", {"default": "cond"})}}
    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load"
    CATEGORY = "spark"
    def load(self, filename):
        path = os.path.join(os.path.dirname(__file__), "saved", os.path.basename(filename) + ".safetensors")
        tensors = load_file(path)
        idxs = sorted({int(k.split("_")[1].split("__")[0]) for k in tensors if k.startswith("cond_")})
        conditioning = []
        for i in idxs:
            d = {}
            for k, v in tensors.items():
                if k.startswith(f"cond_{i}__"):
                    d[k.split("__", 1)[1]] = v
            conditioning.append([tensors[f"cond_{i}"], d])
        print(f"[SparkLoadConditioning] loaded {path}: {len(conditioning)} entries")
        return (conditioning,)

NODE_CLASS_MAPPINGS = {
    "SparkSaveConditioning": SparkSaveConditioning,
    "SparkLoadConditioning": SparkLoadConditioning,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SparkSaveConditioning": "Spark Save Conditioning",
    "SparkLoadConditioning": "Spark Load Conditioning",
}
