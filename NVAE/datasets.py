# ---------------------------------------------------------------
# Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for NVAE. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

"""Code for getting the data loaders."""

import os
import urllib

import math

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.datasets as dset
import torchvision.transforms as transforms
from lmdb_datasets import LMDBDataset
from PIL import Image
from scipy.io import loadmat
from thirdparty.lsun import LSUN
from torch.utils.data import Dataset, Subset

# `preprocessing/` lives at the repository root, one level above NVAE/.
# Add the root to the import path so train.py and evaluate.py can import it.
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing import split  # noqa: E402

# Fixed seed for the SYSU-Shape train/val/test split, independent of --seed,
# so the held-out test images are identical across all scripts.
SYSU_SPLIT_SEED = 42


class StackedMNIST(dset.MNIST):
    def __init__(
        self, root, train=True, transform=None, target_transform=None, download=False
    ):
        super(StackedMNIST, self).__init__(
            root=root,
            train=train,
            transform=transform,
            target_transform=target_transform,
            download=download,
        )

        index1 = np.hstack(
            [
                np.random.permutation(len(self.data)),
                np.random.permutation(len(self.data)),
            ]
        )
        index2 = np.hstack(
            [
                np.random.permutation(len(self.data)),
                np.random.permutation(len(self.data)),
            ]
        )
        index3 = np.hstack(
            [
                np.random.permutation(len(self.data)),
                np.random.permutation(len(self.data)),
            ]
        )
        self.num_images = 2 * len(self.data)

        self.index = []
        for i in range(self.num_images):
            self.index.append((index1[i], index2[i], index3[i]))

    def __len__(self):
        return self.num_images

    def __getitem__(self, index):
        img = np.zeros((28, 28, 3), dtype=np.uint8)
        target = 0
        for i in range(3):
            img_, target_ = (
                self.data[self.index[index][i]],
                int(self.targets[self.index[index][i]]),
            )
            img[:, :, i] = img_
            target += target_ * 10 ** (2 - i)

        img = Image.fromarray(img, mode="RGB")

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


class Binarize(object):
    """This class introduces a binarization transformation"""

    def __call__(self, pic):
        return torch.Tensor(pic.size()).bernoulli_(pic)

    def __repr__(self):
        return self.__class__.__name__ + "()"


class CropCelebA64(object):
    """This class applies cropping for CelebA64. This is a simplified implementation of:
    https://github.com/andersbll/autoencoding_beyond_pixels/blob/master/dataset/celeba.py
    """

    def __call__(self, pic):
        new_pic = pic.crop((15, 40, 178 - 15, 218 - 30))
        return new_pic

    def __repr__(self):
        return self.__class__.__name__ + "()"


def get_loaders(args):
    """Get data loaders for required dataset."""
    return get_loaders_eval(args.dataset, args)


def download_omniglot(data_dir):
    filename = "chardata.mat"
    if not os.path.exists(data_dir):
        os.mkdir(data_dir)
    url = "https://raw.github.com/yburda/iwae/master/datasets/OMNIGLOT/chardata.mat"

    filepath = os.path.join(data_dir, filename)
    if not os.path.exists(filepath):
        filepath, _ = urllib.request.urlretrieve(url, filepath)
        print("Downloaded", filename)

    return


def load_omniglot(data_dir):
    download_omniglot(data_dir)

    data_path = os.path.join(data_dir, "chardata.mat")

    omni = loadmat(data_path)
    train_data = 255 * omni["data"].astype("float32").reshape((28, 28, -1)).transpose(
        (2, 1, 0)
    )
    test_data = 255 * omni["testdata"].astype("float32").reshape(
        (28, 28, -1)
    ).transpose((2, 1, 0))

    train_data = train_data.astype("uint8")
    test_data = test_data.astype("uint8")

    return train_data, test_data


class OMNIGLOT(Dataset):
    def __init__(self, data, transform):
        self.data = data
        self.transform = transform

    def __getitem__(self, index):
        d = self.data[index]
        img = Image.fromarray(d)
        return self.transform(img), 0  # return zero as label.

    def __len__(self):
        return len(self.data)


def get_loaders_eval(dataset, args):
    """Get train and valid loaders for cifar10/tiny imagenet."""
    loader_workers = 8  # NVAE default; the SYSU-Shape branch uses 0 (data held in memory)

    if dataset == "cifar10":
        num_classes = 10
        train_transform, valid_transform = _data_transforms_cifar10(args)
        train_data = dset.CIFAR10(
            root=args.data, train=True, download=True, transform=train_transform
        )
        valid_data = dset.CIFAR10(
            root=args.data, train=False, download=True, transform=valid_transform
        )
    elif dataset == "mnist":
        num_classes = 10
        train_transform, valid_transform = _data_transforms_mnist(args)
        train_data = dset.MNIST(
            root=args.data, train=True, download=True, transform=train_transform
        )
        valid_data = dset.MNIST(
            root=args.data, train=False, download=True, transform=valid_transform
        )
    elif dataset == "stacked_mnist":
        num_classes = 1000
        train_transform, valid_transform = _data_transforms_stacked_mnist(args)
        train_data = StackedMNIST(
            root=args.data, train=True, download=True, transform=train_transform
        )
        valid_data = StackedMNIST(
            root=args.data, train=False, download=True, transform=valid_transform
        )
    elif dataset == "omniglot":
        num_classes = 0
        download_omniglot(args.data)
        train_transform, valid_transform = _data_transforms_mnist(args)
        train_data, valid_data = load_omniglot(args.data)
        train_data = OMNIGLOT(train_data, train_transform)
        valid_data = OMNIGLOT(valid_data, valid_transform)
    elif dataset.startswith("celeba"):
        if dataset == "celeba_64":
            resize = 64
            num_classes = 40
            train_transform, valid_transform = _data_transforms_celeba64(resize)
            train_data = LMDBDataset(
                root=args.data,
                name="celeba64",
                train=True,
                transform=train_transform,
                is_encoded=True,
            )
            valid_data = LMDBDataset(
                root=args.data,
                name="celeba64",
                train=False,
                transform=valid_transform,
                is_encoded=True,
            )
        elif dataset in {"celeba_256"}:
            num_classes = 1
            resize = int(dataset.split("_")[1])
            train_transform, valid_transform = _data_transforms_generic(resize)
            train_data = LMDBDataset(
                root=args.data, name="celeba", train=True, transform=train_transform
            )
            valid_data = LMDBDataset(
                root=args.data, name="celeba", train=False, transform=valid_transform
            )
        else:
            raise NotImplementedError
    elif dataset.startswith("lsun"):
        if dataset.startswith("lsun_bedroom"):
            resize = int(dataset.split("_")[-1])
            num_classes = 1
            train_transform, valid_transform = _data_transforms_lsun(resize)
            train_data = LSUN(
                root=args.data, classes=["bedroom_train"], transform=train_transform
            )
            valid_data = LSUN(
                root=args.data, classes=["bedroom_val"], transform=valid_transform
            )
        elif dataset.startswith("lsun_church"):
            resize = int(dataset.split("_")[-1])
            num_classes = 1
            train_transform, valid_transform = _data_transforms_lsun(resize)
            train_data = LSUN(
                root=args.data,
                classes=["church_outdoor_train"],
                transform=train_transform,
            )
            valid_data = LSUN(
                root=args.data,
                classes=["church_outdoor_val"],
                transform=valid_transform,
            )
        elif dataset.startswith("lsun_tower"):
            resize = int(dataset.split("_")[-1])
            num_classes = 1
            train_transform, valid_transform = _data_transforms_lsun(resize)
            train_data = LSUN(
                root=args.data, classes=["tower_train"], transform=train_transform
            )
            valid_data = LSUN(
                root=args.data, classes=["tower_val"], transform=valid_transform
            )
        else:
            raise NotImplementedError
    elif dataset.startswith("imagenet"):
        num_classes = 1
        resize = int(dataset.split("_")[1])
        assert args.data.replace("/", "")[-3:] == dataset.replace("/", "")[-3:], (
            "the size should match"
        )
        train_transform, valid_transform = _data_transforms_generic(resize)
        train_data = LMDBDataset(
            root=args.data, name="imagenet-oord", train=True, transform=train_transform
        )
        valid_data = LMDBDataset(
            root=args.data, name="imagenet-oord", train=False, transform=valid_transform
        )
    elif dataset.startswith("ffhq"):
        num_classes = 1
        resize = 256
        train_transform, valid_transform = _data_transforms_generic(resize)
        train_data = LMDBDataset(
            root=args.data, name="ffhq", train=True, transform=train_transform
        )
        valid_data = LMDBDataset(
            root=args.data, name="ffhq", train=False, transform=valid_transform
        )
    elif dataset in {"sysu_32", "sysu_64", "sysu_128"}:
        images, split_indices = split.split_dataset(args.data, seed=SYSU_SPLIT_SEED)

        # --data must contain images at the resolution named by --dataset
        # (e.g. sysu_64 -> .../constant/64x64).
        expected = int(dataset.split("_")[-1])
        actual = images[0][0].shape[-1]
        if actual != expected:
            raise ValueError(
                f"--dataset {dataset} expects {expected}x{expected} images, but "
                f"--data {args.data} contains {actual}x{actual} images"
            )

        # The dataset is small, so each split is held in memory and served without
        # loader worker processes. Random horizontal flips for training only.
        num_classes = len(images.classes)
        # Optional mild random crops for training (--random_crop, default off).
        train_data = InMemoryImages(
            images, split_indices["train"], hflip=True,
            crop_scale=getattr(args, "random_crop", 0.0),
        )
        valid_data = InMemoryImages(images, split_indices["val"], hflip=False)
        loader_workers = 0
    else:
        raise NotImplementedError

    train_sampler, valid_sampler = None, None
    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_data)
        valid_sampler = torch.utils.data.distributed.DistributedSampler(valid_data)

    train_queue = torch.utils.data.DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        pin_memory=True,
        num_workers=loader_workers,
        drop_last=True,
    )

    valid_queue = torch.utils.data.DataLoader(
        valid_data,
        batch_size=args.batch_size,
        shuffle=(valid_sampler is None),
        sampler=valid_sampler,
        pin_memory=True,
        num_workers=min(1, loader_workers),
        drop_last=False,
    )

    return train_queue, valid_queue, num_classes


def _data_transforms_cifar10(args):
    """Get data transforms for cifar10."""

    train_transform = transforms.Compose(
        [transforms.RandomHorizontalFlip(), transforms.ToTensor()]
    )

    valid_transform = transforms.Compose([transforms.ToTensor()])

    return train_transform, valid_transform


def _data_transforms_mnist(args):
    """Get data transforms for cifar10."""
    train_transform = transforms.Compose(
        [
            transforms.Pad(padding=2),
            transforms.ToTensor(),
            Binarize(),
        ]
    )

    valid_transform = transforms.Compose(
        [
            transforms.Pad(padding=2),
            transforms.ToTensor(),
            Binarize(),
        ]
    )

    return train_transform, valid_transform


def _data_transforms_stacked_mnist(args):
    """Get data transforms for cifar10."""
    train_transform = transforms.Compose(
        [transforms.Pad(padding=2), transforms.ToTensor()]
    )

    valid_transform = transforms.Compose(
        [transforms.Pad(padding=2), transforms.ToTensor()]
    )

    return train_transform, valid_transform


def _data_transforms_generic(size):
    train_transform = transforms.Compose(
        [
            transforms.Resize(size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )

    valid_transform = transforms.Compose(
        [
            transforms.Resize(size),
            transforms.ToTensor(),
        ]
    )

    return train_transform, valid_transform


def _data_transforms_celeba64(size):
    train_transform = transforms.Compose(
        [
            CropCelebA64(),
            transforms.Resize(size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )

    valid_transform = transforms.Compose(
        [
            CropCelebA64(),
            transforms.Resize(size),
            transforms.ToTensor(),
        ]
    )

    return train_transform, valid_transform


def _data_transforms_lsun(size):
    train_transform = transforms.Compose(
        [
            transforms.Resize(size),
            transforms.RandomCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )

    valid_transform = transforms.Compose(
        [
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
        ]
    )

    return train_transform, valid_transform


class InMemoryImages(Dataset):
    """Images of one split held in memory as a single tensor (no worker processes needed).

    Items are (image, label) like ImageFolder; optional random horizontal flip (p = 0.5).
    Optional random crop: if crop_scale > 0, a square crop covering between crop_scale
    and 100% of the image area, at a random position, is resized back to the full size.
    The crop stays inside the image, so no new border has to be filled in.
    """

    def __init__(self, folder_dataset, indices, hflip=False, crop_scale=0.0):
        items = [folder_dataset[i] for i in indices]
        self.images = torch.stack([img for img, _ in items])
        self.labels = torch.tensor([label for _, label in items])
        self.hflip = hflip
        if not 0.0 <= crop_scale <= 1.0:
            raise ValueError(f"crop_scale must be in [0, 1], got {crop_scale}")
        self.crop_scale = crop_scale

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if self.crop_scale > 0:
            size = img.shape[-1]
            min_side = math.ceil(size * math.sqrt(self.crop_scale))
            side = int(torch.randint(min_side, size + 1, (1,)))
            if side < size:
                y = int(torch.randint(0, size - side + 1, (1,)))
                x = int(torch.randint(0, size - side + 1, (1,)))
                img = img[:, y:y + side, x:x + side]
                img = F.interpolate(img[None], size=(size, size), mode="bilinear",
                                    align_corners=False)[0].clamp(0.0, 1.0)
        if self.hflip and torch.rand(1).item() < 0.5:
            img = img.flip(-1)
        return img, self.labels[i]
