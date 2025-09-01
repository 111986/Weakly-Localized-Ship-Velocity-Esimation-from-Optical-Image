import matplotlib.pyplot as plt
import torch
import numpy as np


def generate_tail_heatmap(h, w, angle_deg, angle_range, sigma=50):
    cy, cx = h // 2, w // 2
    y = np.arange(h).reshape(-1, 1).repeat(w, axis=1)
    x = np.arange(w).reshape(1, -1).repeat(h, axis=0)

    dx = x - cx
    dy = cy - y
    distance = np.sqrt(dx ** 2 + dy ** 2)

    angles = (np.degrees(np.arctan2(dy, dx)) + 360) % 360  # 以x轴正向为0轴，逆时针为正

    lower = (180 + angle_deg - angle_range / 2) % 360
    upper = (180 + angle_deg + angle_range / 2) % 360  # 尾迹角度和船朝向相反

    if lower < upper:
        mask = (angles >= lower) & (angles <= upper)
    else:
        mask = (angles >= lower) | (angles <= upper)  # 考虑-30(330)°到30°的场景

    gaussian = np.exp(-distance ** 2 / (2 * sigma ** 2))
    gaussian *= mask
    gaussian = gaussian / gaussian.max()

    return torch.tensor(gaussian, dtype=torch.float32)


if __name__ == "__main__":
    heatmap = generate_tail_heatmap(512, 512, 12, 40)
    # heatmap = Image.fromarray(np.array(heatmap))
    plt.imshow(heatmap * 255)
    plt.show()
