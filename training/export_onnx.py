import os, json, torch
import torch.nn as nn

OUT_DIR = os.path.join("models", "activity_onnx")
MODEL_PT = os.path.join(OUT_DIR, "model.pt")
LABEL_MAP = os.path.join(OUT_DIR, "label_map.json")
ONNX_OUT = os.path.join(OUT_DIR, "model.onnx")

class TinyCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            # --- replace AdaptiveAvgPool1d(16) with deterministic AvgPool1d
            # For input T=200 → output 16: kernel=13, stride=12 ⇒ (200-13)/12+1 = 16
            nn.AvgPool1d(kernel_size=13, stride=12),
            nn.Flatten(),
            nn.Linear(64*16, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.net(x)

def main():
    if not os.path.exists(MODEL_PT):
        raise FileNotFoundError(MODEL_PT)
    with open(LABEL_MAP,"r", encoding="utf-8") as f:
        lm = {int(k):v for k,v in json.load(f).items()}
    num_classes = len(lm)

    model = TinyCNN(num_classes)
    # weights_only=True is available on recent torch; if your version errors, remove it.
    sd = torch.load(MODEL_PT, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    dummy = torch.randn(1, 3, 200, dtype=torch.float32)  # (B,C,T)
    torch.onnx.export(
        model, dummy, ONNX_OUT,
        input_names=["input"], output_names=["logits"],
        opset_version=17, do_constant_folding=True
    )
    print("Exported ONNX to:", ONNX_OUT)

if __name__ == "__main__":
    main()
