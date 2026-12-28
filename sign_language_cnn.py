"""Sign Language MNIST: CNN that recognises 24 static ASL letters (J and Z need motion)."""
import os, urllib.request
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

torch.manual_seed(42); np.random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
URL = "https://raw.githubusercontent.com/namas191297/sign_language_mnist_cnn/HEAD/data/"

def load(name):
    if not os.path.exists(name):
        print("Downloading", name); urllib.request.urlretrieve(URL + name, name)
    df = pd.read_csv(name)
    y = df.pop("label").values
    y = np.where(y > 9, y - 1, y)          # label 9 (J) is unused, so map to 0..23
    x = df.values.reshape(-1, 1, 28, 28).astype("float32") / 255.0
    return torch.tensor(x), torch.tensor(y, dtype=torch.long)

x_train, y_train = load("sign_mnist_train.csv")
x_test, y_test = load("sign_mnist_test.csv")
letters = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]

def augment(x):
    """Random rotation (+-10 deg), zoom (+-10%) and shift, applied to training batches."""
    n = len(x)
    a = (torch.rand(n) - .5) * 0.35
    s = 1 + (torch.rand(n) - .5) * 0.2
    t = torch.zeros(n, 2, 3)
    t[:, 0, 0] = a.cos() * s; t[:, 0, 1] = -a.sin() * s
    t[:, 1, 0] = a.sin() * s; t[:, 1, 1] = a.cos() * s
    t[:, :, 2] = (torch.rand(n, 2) - .5) * 0.2
    grid = F.affine_grid(t.to(x.device), x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

model = nn.Sequential(
    block(1, 32), block(32, 64), block(64, 128), nn.Flatten(),
    nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 24)).to(device)

EPOCHS, BATCH = 8, 128
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, epochs=EPOCHS,
                                            steps_per_epoch=(len(x_train) + BATCH - 1) // BATCH)
losses, accs = [], []
for epoch in range(EPOCHS):
    model.train(); total = correct = 0
    for idx in torch.randperm(len(x_train)).split(BATCH):
        xb, yb = augment(x_train[idx].to(device)), y_train[idx].to(device)
        out = model(xb); loss = F.cross_entropy(out, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        total += loss.item() * len(idx); correct += (out.argmax(1) == yb).sum().item()
    losses.append(total / len(x_train)); accs.append(correct / len(x_train))
    print(f"epoch {epoch+1:2d}/{EPOCHS}  loss {losses[-1]:.4f}  train acc {accs[-1]:.4f}", flush=True)

model.eval()
with torch.no_grad():
    pred = torch.cat([model(b.to(device)).argmax(1).cpu() for b in x_test.split(512)])
acc = accuracy_score(y_test, pred)
report = classification_report(y_test, pred, target_names=letters, digits=4)
print(f"\nTEST ACCURACY: {acc:.4f}\n{report}")
print("parameters:", sum(p.numel() for p in model.parameters()))
open("results.txt", "w").write(f"Test accuracy: {acc:.4f}\n\n{report}")
torch.save(model.state_dict(), "sign_model.pt")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(range(1, EPOCHS+1), losses); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
ax[1].plot(range(1, EPOCHS+1), accs); ax[1].set_title("Training accuracy"); ax[1].set_xlabel("epoch")
plt.tight_layout(); plt.savefig("training_curves.png", dpi=150)
fig, ax = plt.subplots(figsize=(10, 10))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=letters, ax=ax, colorbar=False)
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)
