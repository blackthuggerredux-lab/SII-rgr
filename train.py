import os, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import ResNet18_Weights
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_auc_score,
                             roc_curve, precision_recall_curve, auc)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ---------- Настройки ----------
DATA_DIR = Path.home() / ".cache/kagglehub/competitions/ieee-ai-and-ml-demystified/train/train"
OUT_DIR = Path("results"); OUT_DIR.mkdir(exist_ok=True)
SEED, IMG_SIZE, BATCH_SIZE, NUM_EPOCHS, LR, VAL_SPLIT = 42, 224, 32, 5, 1e-3, 0.2

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ---------- Устройство ----------
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Устройство: {device}")

# ---------- Данные ----------
def collect_files(d):
    files, labels = [], []
    for f in Path(d).iterdir():
        n = f.name.lower()
        if n.startswith("cat."): files.append(f); labels.append(0)
        elif n.startswith("dog."): files.append(f); labels.append(1)
    return files, labels

files, labels = collect_files(DATA_DIR)
print(f"Найдено {len(files)} изображений. Кошек: {labels.count(0)}, Собак: {labels.count(1)}")
tr_f, va_f, tr_l, va_l = train_test_split(files, labels, test_size=VAL_SPLIT,
                                          random_state=SEED, stratify=labels)
print(f"Train: {len(tr_f)}, Val: {len(va_f)}")

class DS(Dataset):
    def __init__(self, files, labels, tf): self.files, self.labels, self.tf = files, labels, tf
    def __len__(self): return len(self.files)
    def __getitem__(self, i): return self.tf(Image.open(self.files[i]).convert("RGB")), self.labels[i]

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE+32, IMG_SIZE+32)), transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE+32, IMG_SIZE+32)), transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

train_dl = DataLoader(DS(tr_f, tr_l, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_dl   = DataLoader(DS(va_f, va_l, val_tf),   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ---------- Модель ----------
model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ---------- Обучение ----------
history = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[]}
for ep in range(NUM_EPOCHS):
    model.train(); rl, c, t = 0.0, 0, 0
    for x, y in tqdm(train_dl, desc=f"Epoch {ep+1}/{NUM_EPOCHS} [train]"):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(); out = model(x); loss = criterion(out, y)
        loss.backward(); optimizer.step()
        rl += loss.item()*x.size(0); c += (out.argmax(1)==y).sum().item(); t += x.size(0)
    tr_loss, tr_acc = rl/t, c/t

    model.eval(); vl, vc, vt = 0.0, 0, 0
    with torch.no_grad():
        for x, y in tqdm(val_dl, desc=f"Epoch {ep+1}/{NUM_EPOCHS} [val]"):
            x, y = x.to(device), y.to(device)
            out = model(x); loss = criterion(out, y)
            vl += loss.item()*x.size(0); vc += (out.argmax(1)==y).sum().item(); vt += x.size(0)
    va_loss, va_acc = vl/vt, vc/vt
    history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
    history["val_loss"].append(va_loss);   history["val_acc"].append(va_acc)
    print(f"Epoch {ep+1}: tr_loss={tr_loss:.4f}, tr_acc={tr_acc:.4f}, val_loss={va_loss:.4f}, val_acc={va_acc:.4f}")

# ---------- Финальная оценка ----------
model.eval(); preds, probs, trues = [], [], []
with torch.no_grad():
    for x, y in tqdm(val_dl, desc="Eval"):
        x = x.to(device); out = model(x)
        probs.extend(torch.softmax(out, 1)[:,1].cpu().numpy())
        preds.extend(out.argmax(1).cpu().numpy()); trues.extend(y.numpy())
preds, probs, trues = np.array(preds), np.array(probs), np.array(trues)

metrics = {"accuracy": float(accuracy_score(trues, preds)),
           "precision": float(precision_score(trues, preds)),
           "recall": float(recall_score(trues, preds)),
           "f1": float(f1_score(trues, preds)),
           "roc_auc": float(roc_auc_score(trues, probs))}
print("\nМетрики:", json.dumps(metrics, indent=2))
report = classification_report(trues, preds, target_names=["cat","dog"])
print(report)
(OUT_DIR/"classification_report.txt").write_text(report)
json.dump(metrics, open(OUT_DIR/"metrics.json","w"), indent=2)
json.dump(history, open(OUT_DIR/"history.json","w"), indent=2)

# ---------- Графики ----------
# Кривые обучения
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(history["train_loss"], label="train"); ax[0].plot(history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
ax[1].plot(history["train_acc"], label="train"); ax[1].plot(history["val_acc"], label="val")
ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT_DIR/"training_curves.png", dpi=150); plt.close()

# Матрица ошибок
cm = confusion_matrix(trues, preds)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["cat","dog"], yticklabels=["cat","dog"])
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix")
plt.tight_layout(); plt.savefig(OUT_DIR/"confusion_matrix.png", dpi=150); plt.close()

# ROC-кривая
fpr, tpr, _ = roc_curve(trues, probs)
plt.figure(figsize=(5,4))
plt.plot(fpr, tpr, label=f"AUC = {auc(fpr,tpr):.4f}")
plt.plot([0,1],[0,1],"--",color="gray")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curve"); plt.legend()
plt.tight_layout(); plt.savefig(OUT_DIR/"roc_curve.png", dpi=150); plt.close()

# PR-кривая
pr, rc, _ = precision_recall_curve(trues, probs)
plt.figure(figsize=(5,4)); plt.plot(rc, pr)
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve")
plt.tight_layout(); plt.savefig(OUT_DIR/"pr_curve.png", dpi=150); plt.close()

# Примеры предсказаний
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
idx = np.random.choice(len(va_f), 8, replace=False)
with torch.no_grad():
    for ax, i in zip(axes.flatten(), idx):
        img = Image.open(va_f[i]).convert("RGB")
        x = val_tf(img).unsqueeze(0).to(device)
        p = model(x).argmax(1).item()
        ax.imshow(img)
        ax.set_title(f"True: {'cat' if va_l[i]==0 else 'dog'}\nPred: {'cat' if p==0 else 'dog'}",
                     color="green" if p==va_l[i] else "red")
        ax.axis("off")
plt.tight_layout(); plt.savefig(OUT_DIR/"sample_predictions.png", dpi=150); plt.close()

torch.save(model.state_dict(), OUT_DIR/"resnet18_catsdogs.pth")
print(f"\n✅ Результаты сохранены в: {OUT_DIR.resolve()}")

