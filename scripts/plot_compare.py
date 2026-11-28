import json
import matplotlib.pyplot as plt

names = ["baseline", "relu", "cnn"]
hist = {n: json.load(open(f"history_{n}.json")) for n in names}

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for n in names:
    ep = range(1, len(hist[n]["train_loss"]) + 1)
    ax[0].plot(ep, hist[n]["train_loss"], marker="o", label=n)
    ax[1].plot(ep, hist[n]["val_loss"], marker="o", label=n)
    ax[2].plot(ep, hist[n]["val_acc"], marker="o", label=n)
for a, t in zip(ax, ["Train Loss", "Validation Loss", "Validation Accuracy (%)"]):
    a.set_title(t); a.set_xlabel("Epoch"); a.legend(); a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("compare.png", dpi=150)
plt.show()