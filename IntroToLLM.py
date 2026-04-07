import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)

BATCH_SIZE  = 64
EPOCHS      = 5
LR          = 1e-3
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_PATH   = "mnist_cnn.pth"

class MNISTClassifier(nn.Module):

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":

    print(f"Using device: {DEVICE}")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_dataset = datasets.MNIST(root="./data", train=True,  download=True, transform=transform)
    test_dataset  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Train samples: {len(train_dataset):,}  |  Test samples: {len(test_dataset):,}")
    model = MNISTClassifier().to(DEVICE)
    print(f"\nModel architecture:\n{model}")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {total_params:,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    def evaluate(loader):
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                total   += labels.size(0)
        return correct / total

    history = {"train_loss": [], "train_acc": [], "test_acc": []}

    print("\n--- Training ---")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = correct = total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct      += (outputs.argmax(dim=1) == labels).sum().item()
            total        += labels.size(0)

        train_loss = running_loss / total
        train_acc  = correct / total
        test_acc   = evaluate(test_loader)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch}/{EPOCHS}  |  Loss: {train_loss:.4f}  |  "
              f"Train Acc: {train_acc*100:.2f}%  |  Test Acc: {test_acc*100:.2f}%")

    
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"\nModel saved to '{SAVE_PATH}'")

    
    epochs_range = range(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs_range, history["train_loss"], marker="o", label="Train Loss")
    axes[0].set_title("Training Loss"); axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss"); axes[0].legend()

    axes[1].plot(epochs_range, history["train_acc"], marker="o", label="Train Acc")
    axes[1].plot(epochs_range, history["test_acc"],  marker="s", label="Test Acc")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy"); axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.show()

    model.eval()
    images, labels = next(iter(test_loader))
    images, labels = images[:16].to(DEVICE), labels[:16]
    preds = model(images).argmax(dim=1).cpu()

    fig, axes = plt.subplots(2, 8, figsize=(14, 4))
    for i, ax in enumerate(axes.flat):
        img = images[i].cpu().squeeze().numpy()
        ax.imshow(img, cmap="gray")
        color = "green" if preds[i] == labels[i] else "red"
        ax.set_title(f"P:{preds[i]} T:{labels[i]}", color=color, fontsize=8)
        ax.axis("off")
    plt.suptitle("Sample Predictions (green=correct, red=wrong)", fontsize=11)
    plt.tight_layout()
    plt.savefig("sample_predictions.png", dpi=150)
    plt.show()

    final_acc = evaluate(test_loader)
    print(f"\n{'='*45}")
    print(f"  Final Test Accuracy: {final_acc*100:.2f}%")
    print(f"{'='*45}")
