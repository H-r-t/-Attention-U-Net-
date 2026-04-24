import matplotlib.pyplot as plt
import torch


def visualize(model, image, mask):
    model.eval()

    with torch.no_grad():
        pred = model(image.unsqueeze(0))

    pred = torch.sigmoid(pred).squeeze().cpu().numpy()

    plt.figure(figsize=(10, 3))

    plt.subplot(1, 3, 1)
    plt.title("Image")
    plt.imshow(image.squeeze(), cmap="gray")

    plt.subplot(1, 3, 2)
    plt.title("GT")
    plt.imshow(mask.squeeze(), cmap="gray")

    plt.subplot(1, 3, 3)
    plt.title("Prediction")
    plt.imshow(pred > 0.5, cmap="gray")

    plt.show()