import matplotlib.pyplot as plt
import torch
from torch import optim, Tensor
from torch.nn import Module
from torch.nn.modules import loss
from torch.utils.data.dataloader import DataLoader


def train_step(model: Module, dataloader: DataLoader, optimizer: optim, loss_fn: loss, device: str = "cpu") \
        -> tuple[float, float]:
    avg_loss = 0
    avg_acc = 0
    model.train()
    for i, (xb, yb) in enumerate(dataloader):
        if device != "cpu":
            xb, yb = xb.to(device), yb.to(device)

        predictions = model(xb)

        criterion = loss_fn(predictions, yb)

        optimizer.zero_grad()

        criterion.backward()

        optimizer.step()

        avg_loss += criterion.item()
        avg_acc += get_accuracy(yb, predictions)

        if i % 500 == 0:
            print(f"Batch {i} out of {len(dataloader)}")

    return avg_loss / len(dataloader), avg_acc / len(dataloader)


def test_step(model: Module, dataloader: DataLoader, loss_fn: loss, device: str = "cpu") -> tuple[float, float]:
    avg_loss = 0
    avg_acc = 0
    model.eval()
    with torch.inference_mode():
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            predictions = model(xb)

            loss = loss_fn(predictions, yb)

            avg_loss += loss.item()
            avg_acc += get_accuracy(yb, predictions)

    return avg_loss / len(dataloader), avg_acc / len(dataloader)


def get_accuracy(y: Tensor, y_prediction_logits: Tensor):
    return (y == y_prediction_logits.argmax(dim=1)).sum() / len(y)


def plot_predictions_image_grid(images: Tensor,
                                labels_true: list,
                                labels_pred: list,
                                grid_size: tuple[int, int] = (3, 3),
                                fig_size: tuple[int, int] = (10, 7)):
    rows, cols = grid_size
    image_count = rows * cols

    indices = torch.randint(0, len(images), (image_count,))

    plt.figure(figsize=fig_size)

    for i, img_idx in enumerate(indices):
        plt.subplot(rows, cols, i + 1)

        true_label = labels_true[img_idx]
        pred_label = labels_pred[img_idx]
        color = "green" if true_label == pred_label else "red"

        plt.title(f"Pred: {pred_label} | True: {true_label}", color=color, fontsize=10)
        plt.axis("off")

        img = images[img_idx].cpu()
        if img.ndim == 3 and img.shape[0] == 1:
            img = img.squeeze(0)
            plt.imshow(img, cmap="gray")
        elif img.ndim == 3 and img.shape[0] == 3:
            plt.imshow(img.permute(1, 2, 0))
        else:
            plt.imshow(img, cmap="gray")

    plt.tight_layout()
    plt.show()
