import matplotlib.pyplot as plt
import torch
from torch import optim, Tensor
from torch.nn import Module
from torch.nn.modules import loss
from torch.utils.data.dataloader import DataLoader


def train_step(model: Module, dataloader: DataLoader, optimizer: optim, loss_fn: loss, device: str) \
        -> tuple[float, float]:
    avg_loss = 0
    avg_acc = 0
    model.train()
    for xb, yb in dataloader:
        if device != "cpu":
            xb, yb = xb.to(device), yb.to(device)

        predictions = model(xb)

        criterion = loss_fn(predictions, yb)

        optimizer.zero_grad()

        criterion.backward()

        optimizer.step()

        avg_loss += criterion.item()
        avg_acc += get_accuracy(yb, predictions)

    return avg_loss / len(dataloader), avg_acc / len(dataloader)


def get_accuracy(y: Tensor, y_prediction_logits: Tensor):
    return (y == y_prediction_logits.argmax(dim=1)).sum() / len(y)


def plot_predictions_image_grid(images: Tensor,
                                labels_true: Tensor,
                                labels_pred: Tensor,
                                grid_size: tuple[int, int] = (3, 3),
                                fig_size: tuple[int, int] = (10, 7)):
    rows, cols = grid_size
    image_count = rows * cols

    indices = torch.randint(0, len(images), (image_count,))

    plt.figure(figsize=fig_size)

    for i, img_idx in enumerate(indices):
        plt.subplot(rows, cols, i + 1)

        true_label = labels_true[img_idx].item()
        pred_label = labels_pred[img_idx].item()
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
