import os, json
import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report
from datasets import load_wisdm, window_by_count, label_map_from_y, encode_y, subject_split

OUT_DIR = os.path.join("models", "activity_onnx")
os.makedirs(OUT_DIR, exist_ok=True)

class TinyCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(),
            nn.Linear(64*16, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):  # (B,C,T)
        return self.net(x)

def make_dataloader(X, y, scaler, batch_size=128, shuffle=True):
    N, T, C = X.shape
    X2 = X.reshape(N*T, C)
    X2 = scaler.transform(X2)
    Xs = X2.reshape(N, T, C).transpose(0,2,1)  # (N,C,T)
    tensX = torch.tensor(Xs, dtype=torch.float32)
    tensY = torch.tensor(y, dtype=torch.long)
    ds = torch.utils.data.TensorDataset(tensX, tensY)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def train_one_epoch(model, dl, opt, crit, device):
    model.train()
    total = 0; correct = 0; loss_sum = 0.0
    for Xb, yb in dl:
        Xb, yb = Xb.to(device), yb.to(device)
        opt.zero_grad()
        logits = model(Xb)
        loss = crit(logits, yb)
        loss.backward()
        opt.step()
        loss_sum += float(loss.item()) * Xb.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == yb).sum().item())
        total += Xb.size(0)
    return loss_sum/total, correct/total

@torch.no_grad()
def eval_model(model, dl, device):
    model.eval()
    ys, ps = [], []
    for Xb, yb in dl:
        Xb = Xb.to(device)
        logits = model(Xb)
        preds = logits.argmax(dim=1).cpu().numpy()
        ys.extend(yb.numpy().tolist())
        ps.extend(preds.tolist())
    ys = np.array(ys); ps = np.array(ps)
    f1 = f1_score(ys, ps, average="macro")
    return f1, ys, ps

def main():
    raw_path = os.path.join("data_samples", "WISDM_ar_v1.1_raw.txt")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Put WISDM file at: {raw_path}")
    df = load_wisdm(raw_path)

    X, y, groups = window_by_count(df, window_len=200, stride=100)  # ~10s windows @~20Hz
    label_map = label_map_from_y(y)
    y_enc = encode_y(y, label_map)

    with open(os.path.join(OUT_DIR, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({int(k):v for k,v in label_map.items()}, f, indent=2)

    idx_tr, idx_te = subject_split(X, y_enc, groups, test_size=0.2)
    Xtr, Xte = X[idx_tr], X[idx_te]
    ytr, yte = y_enc[idx_tr], y_enc[idx_te]

    scaler = StandardScaler()
    scaler.fit(Xtr.reshape(-1, 3))
    joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.joblib"))

    dl_tr = make_dataloader(Xtr, ytr, scaler, batch_size=128, shuffle=True)
    dl_te = make_dataloader(Xte, yte, scaler, batch_size=256, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyCNN(num_classes=len(label_map)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()

    best_f1 = 0.0
    for epoch in range(15):
        tr_loss, tr_acc = train_one_epoch(model, dl_tr, opt, crit, device)
        f1, ys, ps = eval_model(model, dl_te, device)
        print(f"Epoch {epoch+1:02d} | train_loss={tr_loss:.4f} acc={tr_acc:.3f} | val_f1={f1:.3f}")
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "model.pt"))

    # --- Final report (after loading best state)
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "model.pt"), map_location=device))
    f1, ys, ps = eval_model(model, dl_te, device)
    print("Best F1 (macro):", best_f1)

    from sklearn.metrics import classification_report

    # ys/ps are integer indices; decode using label_map (index->name)
    y_true_names = [label_map[int(i)] for i in ys]
    y_pred_names = [label_map[int(i)] for i in ps]

    print(classification_report(y_true_names, y_pred_names, digits=3))


if __name__ == "__main__":
    main()
