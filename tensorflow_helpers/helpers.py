import numpy as np
from matplotlib import pyplot as plt


def plot_predictions_image_grid(images, labels_true, labels_pred, grid_size=(3, 3), fig_size=(10, 7)):
    rows, cols = grid_size
    count = rows * cols
    indices = np.random.choice(len(images), count, replace=False)

    plt.figure(figsize=fig_size)
    for i, idx in enumerate(indices):
        plt.subplot(rows, cols, i + 1)
        true_label = labels_true[idx]
        pred_label = labels_pred[idx]
        color = "green" if true_label == pred_label else "red"
        plt.title(f"Pred: {pred_label} | True: {true_label}", color=color, fontsize=10)
        plt.axis("off")
        plt.imshow(images[idx].squeeze(), cmap="gray")
    plt.tight_layout()
    plt.show()
