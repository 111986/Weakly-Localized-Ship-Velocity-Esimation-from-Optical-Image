import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from utils import generate_tail_heatmap
from pathlib import PurePosixPath


def build_ship_velocity_dataset(img_path, angel_range, max_velocity, mode="train"):
    dataset = ShipVelocityDataset
    return dataset(
        img_path=img_path,
        mode=mode,
        angel_range=angel_range,
        max_velocity=max_velocity,
        augment=mode == "train",  # augmentation
    )


class Compose(object):
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img, label):
        for transform in self.transform:
            img, label = transform(img, label)
        return img, label


class Normalize(object):
    def __init__(self, mean=(0., 0., 0.), std=(1., 1., 1.)):
        self.mean = mean
        self.std = std

    def __call__(self, img, label):
        img = np.array(img).astype(np.float32)
        img /= 255.0
        img -= self.mean
        img /= self.std
        return img, label


class ToTensor(object):
    def __call__(self, img, label):
        img = np.array(img).astype(np.float32).transpose((2, 0, 1))
        img = torch.from_numpy(img).float()
        label = [float(label[0]), float(label[1]), torch.tensor(float(label[2]))]
        return img, label


class RandomRotate(object):
    def __init__(self, degree):
        self.degree = degree

    def __call__(self, img, label):
        rotate_degree = random.uniform(-1 * self.degree, self.degree)
        img = img.rotate(rotate_degree, Image.BILINEAR)
        label[0] = 90 - float(label[0]) + rotate_degree
        return img, label


class ShipVelocityDataset(Dataset):
    def __init__(self, img_path, mode, angel_range=30, max_velocity=40, augment=False):
        super().__init__()
        self.img_path = img_path
        # image_path = self.img_path / mode / "image"
        # label_path = self.img_path / mode / "label"
        image_path = os.path.join(img_path, mode, "image")
        label_path = os.path.join(img_path, mode, "label")
        self.image = []
        self.label = []
        self.angle_range = angel_range
        with open(os.path.join(label_path, "label.txt"), 'r') as f:
            content = f.read()
        content_cut = content.split('\n')
        for i in content_cut:
            if i.strip():
                i = i.strip()
                img_id = i.split(' ')[0]
                rotary = i.split(' ')[1]
                ship_length = i.split(' ')[2]
                velocity = float(i.split(' ')[-1]) / max_velocity
                self.image.append(os.path.join(image_path, img_id))
                self.label.append([rotary, ship_length, str(velocity)])
        self.transforms = self.build_transforms(augment)

    def __getitem__(self, index):
        img_path, label = self.image[index], self.label[index]
        img = Image.open(img_path).convert('RGB')
        img, label = self.transforms(img, label)
        h, w = img.shape[1:3]
        heatmap = generate_tail_heatmap(h//32, w//32, label[0], self.angle_range, label[1]/8)
        return {"img": img, "heatmap": heatmap, "speed": label[2]}

    def __len__(self):
        return len(self.image)

    @staticmethod
    def build_transforms(augment):
        """Builds and appends transforms to the list."""
        if augment:
            transforms = Compose(
                [RandomRotate(90), Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensor()])
        else:
            transforms = Compose([Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensor()])
        return transforms


if __name__ == "__main__":
    dataset_ = ShipVelocityDataset(r"\\192.168.100.52\PersonalWork\曾子恒\ship_ais_dataset", "train", augment=True)
    dataloader_ = DataLoader(dataset_, 1, shuffle=False, num_workers=0)


