"""Usage: python inference.py image.jpg [more.jpg ...]   (offline, CPU)"""
import argparse, json
from pathlib import Path
import torch
from common import build_model, decide, load_image, preprocess

ROOT = Path(__file__).parent

def load(weights_dir=ROOT / "weights"):
    meta = json.loads((Path(weights_dir) / "meta.json").read_text())
    model = build_model(meta["arch"], len(meta["classes"]))
    state = torch.load(Path(weights_dir) / "model_weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)  # float16 weights are copied into a float32 model
    return model.eval(), meta

@torch.inference_mode()
def predict(model, meta, path):
    logits = model(preprocess(load_image(path)).unsqueeze(0))[0]
    label, conf, action = decide(logits, meta["temperature"], meta["threshold"], meta["classes"])
    return {"image": str(path), "prediction": label, "confidence": round(conf, 4), "decision": action}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    torch.set_num_threads(1)
    model, meta = load()
    for p in args.images:
        try:
            print(json.dumps(predict(model, meta, p)))
        except (OSError, ValueError) as e:  # unreadable frame: fail safe and record
            print(json.dumps({"image": p, "prediction": "unfamiliar", "confidence": 0.0,
                              "decision": "record", "error": str(e)}))
