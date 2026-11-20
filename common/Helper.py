from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import Compose, Resize, RandomHorizontalFlip, ToTensor, Normalize
from torch.optim.lr_scheduler import ReduceLROnPlateau
from utils.convert_to_rgb import ConvertToRGB
from torch import load , save , no_grad , randn
from torch.optim import Adam

class Helper:

    def __init__(self,device):
        self.device = device

    def load_data(self, train_dir, val_dir , img_size, batch_size):
        """
        Load the dataset from the specified directory and apply preprocessing.
        """

        train_transforms = Compose(
            [
                ConvertToRGB(),
                Resize((img_size, img_size)),
                RandomHorizontalFlip(),
                ToTensor(),
                Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

        train_dataset = ImageFolder(
            root=train_dir,
            transform=train_transforms
        )

        eval_transforms = Compose(
            [
                ConvertToRGB(),
                Resize((img_size, img_size)),
                ToTensor(),
                Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        test_dataset = ImageFolder(root=val_dir, transform=eval_transforms)

        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=6,
            pin_memory=True,
            persistent_workers=True
        )

        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=6,
            pin_memory=True,
            persistent_workers=True,
        )

    def train(self , dataloader, model, loss_fn, optimizer):
        size = len(dataloader.dataset)
        model.train()
        total_loss, correct = 0.0, 0
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(self.device), y.to(self.device)

            pred = model(X)
            loss = loss_fn(pred, y)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item() * X.size(0)
            correct += (pred.argmax(1) == y).sum().item()

            if batch % 100 == 0:
                current = (batch + 1) * len(X)
                print(f"loss: {loss.item():>7f}  [{current:>5d}/{size:>5d}]")

        return total_loss / size, correct / size

    def evaluate(self,dataloader, model, loss_fn):
        size = len(dataloader.dataset)
        model.eval()
        total_loss, correct = 0.0, 0
        with no_grad():
            for X, y in dataloader:
                X, y = X.to(self.device), y.to(self.device)
                pred = model(X)
                total_loss += loss_fn(pred, y).item() * X.size(0)
                correct += (pred.argmax(1) == y).sum().item()
        return total_loss / size, correct / size

    def plot_history(self,history, title=""):
        import matplotlib.pyplot as plt

        epochs = range(1, len(history["train_loss"]) + 1)
        best = history["val_loss"].index(min(history["val_loss"])) + 1

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(epochs, history["train_loss"], label="train")
        ax1.plot(epochs, history["val_loss"], label="validation")
        ax1.axvline(best, ls="--", c="gray", label=f"best (epoch {best})")
        ax1.set(xlabel="epoch", ylabel="loss", title="Loss")
        ax1.legend()

        ax2.plot(epochs, history["train_acc"], label="train")
        ax2.plot(epochs, history["val_acc"], label="validation")
        ax2.axvline(best, ls="--", c="gray")
        ax2.set(xlabel="epoch", ylabel="accuracy", title="Accuracy")
        ax2.legend()

        fig.suptitle(title)
        plt.tight_layout()
        plt.show()

    def fit(self,model, train_loader, val_loader, loss_fn, optimizer,
            epochs=50, patience=5, ckpt="best.pt"):
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=2)
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        best_val_loss, bad_epochs = float("inf"), 0

        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}\n-------------------------------")
            train_loss, train_acc = self.train(train_loader, model, loss_fn, optimizer)
            val_loss, val_acc = self.evaluate(val_loader, model, loss_fn)
            scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            print(f"train loss {train_loss:.4f} acc {train_acc:.2%} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.2%} | "
                  f"lr {optimizer.param_groups[0]['lr']:.0e}\n")

            if val_loss < best_val_loss - 1e-4:
                best_val_loss, bad_epochs = val_loss, 0
                save(model.state_dict(), ckpt)
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"Early stop at epoch {epoch + 1}")
                    break

        model.load_state_dict(load(ckpt))  # restore best epoch
        return history

    def prune_iterative(self, architecture , unpruned_model_path , train_loader, test_loader, loss_fn, num_classes):
        import torch_pruning as tp

        history = []

        last_test_acc = 0

        i=0
        while last_test_acc > 0.99:

            model = architecture(num_classes=num_classes)
            model = tp.load_state_dict(model, state_dict=load(f"final_arch_pruned_v{i}.pth" if i != 0 else unpruned_model_path ,
                                                                    map_location=self.device,
                                                                    weights_only=False))
            model = model.to(self.device)
            model.eval()
            pruner = tp.pruner.MagnitudePruner(
                model, example_inputs=randn(1, 3, 128, 128).to(self.device),
                importance=tp.importance.MagnitudeImportance(p=2),
                pruning_ratio=0.1,
                ignored_layers=[model.classifier[-1]])  # keep the output layer
            pruner.step()
            test_loss, test_acc = self.evaluate(test_loader, model, loss_fn)
            print(f"After prune : test loss {test_loss:.4f} acc {test_acc:.2%}")
            print("========================Retraining===============================")
            optimizer = Adam(model.parameters(), lr=0.01)
            history.append(self.fit(model, train_loader, test_loader, loss_fn, optimizer))
            print("========================Retraining Done===============================")
            test_loss, test_acc = self.evaluate(test_loader, model, loss_fn)
            print(f"After retraining : test loss {test_loss:.4f} acc {test_acc:.2%}")
            print("========================Fine Tuning===============================")
            optimizer = Adam(model.parameters(), lr=0.0001)
            history.append(self.fit(model, train_loader, test_loader, loss_fn, optimizer))
            print("========================Fine Tuning Done===============================")
            print(f"After fine tuning : test loss {test_loss:.4f} acc {test_acc:.2%}")
            i+=1
            if test_acc > 0.99:
                save(tp.state_dict(model), f"final_arch_pruned_v{i + 1}.pth")

        return history