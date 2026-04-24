import os
import random
import numpy as np
import torch
from skimage.io import imread
from torch.utils.data import Dataset

from project.utils.utils import crop_sample, pad_sample, resize_sample, normalize_volume


class BrainSegmentationDataset(Dataset):

    def __init__(
        self,
        images_dir,
        image_size=256,
        subset="all",   # ⭐ 用all最稳
        random_sampling=False,
    ):
        assert subset in ["all", "train", "validation"]

        volumes = {}
        masks = {}

        print("reading images...")

        for (dirpath, _, filenames) in os.walk(images_dir):
            image_slices = []
            mask_slices = []

            for filename in sorted(
                filter(lambda f: ".tif" in f, filenames),
                key=lambda x: int(x.split(".")[-2].split("_")[4]),
            ):
                filepath = os.path.join(dirpath, filename)

                if "mask" in filename:
                    mask_slices.append(imread(filepath, as_gray=True))
                else:
                    image_slices.append(imread(filepath))

            if len(image_slices) > 0:
                patient_id = dirpath.split("/")[-1]
                volumes[patient_id] = np.array(image_slices[1:-1])
                masks[patient_id] = np.array(mask_slices[1:-1])

        self.patients = sorted(volumes)

        self.volumes = [(volumes[k], masks[k]) for k in self.patients]

        # ===== 预处理 =====
        self.volumes = [crop_sample(v) for v in self.volumes]
        self.volumes = [pad_sample(v) for v in self.volumes]
        self.volumes = [resize_sample(v, size=image_size) for v in self.volumes]
        self.volumes = [(normalize_volume(v), m) for v, m in self.volumes]

        # ===== mask加通道 =====
        self.volumes = [(v, m[..., np.newaxis]) for (v, m) in self.volumes]

        # ===== 建索引 =====
        num_slices = [v.shape[0] for v, m in self.volumes]
        self.index = list(
            zip(
                sum([[i] * num_slices[i] for i in range(len(num_slices))], []),
                sum([list(range(x)) for x in num_slices], []),
            )
        )

        self.random_sampling = random_sampling

        print("dataset ready")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        patient, slice_n = self.index[idx]

        v, m = self.volumes[patient]
        image = v[slice_n]
        mask = m[slice_n]

        # ===== shape调整 =====
        image = image.transpose(2, 0, 1)
        mask = mask.transpose(2, 0, 1)

        # ===== ⭐关键：mask处理 =====
        if mask.max() > 1:
            mask = mask / 255.0

        mask = (mask > 0.5).astype(np.float32)

        image = image.astype(np.float32)

        return torch.from_numpy(image), torch.from_numpy(mask)