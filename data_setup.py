import snntorch as snn
import torch

from snntorch import spikegen

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def setup_mnist(batch_size=128, data_path='data/mnist'):
    transform = get_transform(mu=0.1307, std=0.3081)


    mnist_train = datasets.MNIST(data_path, train=True, download=True, transform=transform)
    mnist_test = datasets.MNIST(data_path, train=False, download=True, transform=transform)

    train_loader = DataLoader(mnist_train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(mnist_test, batch_size=batch_size, shuffle=True)

    return train_loader, test_loader

def setup_fashion(batch_size=128, data_path='data/fashion'):
    transform = get_transform(mu=0.2860, std=0.3530)  # https://medium.com/@kemran.sharifov/classifying-fashion-with-a-cnn-a-complete-pytorch-walkthrough-f4312523d94b

    fashion_train = datasets.FashionMNIST(data_path, train=True, download=True, transform=transform)
    fashion_test = datasets.FashionMNIST(data_path, train=False, download=True, transform=transform)

    train_loader = DataLoader(fashion_train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(fashion_test, batch_size=batch_size, shuffle=True)

    return train_loader, test_loader

def get_transform(mu, std):
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize((mu,), (std,))
    ])
    # I don't know why the paper doesn't just opt not to do the normalization transform
    # instead of doing denormalization after the fact
    # I am begrudgingly doing this for Fashion to keep time measurement values comparable to each other


    return transform

# Putting this in here so I don't have to do another import in the main script for spikegen
def gen_spikes_nonencoded(x: torch.Tensor, num_steps):
    spikes = spikegen.rate(x.float(), num_steps=num_steps)
    return spikes


def binary_threshold_encoding(x: torch.Tensor, num_steps, std=0.3081, mu=0.1307):
    # They don't mention this in the paper, but the pixel values need to be scaled back up
    # by multiplying by 255 to get out of the [0, 1] range as well as be denormalized
    denormalized_x = ((x * std) + mu) * 255
    mask = denormalized_x > 128

    denormalized_x.masked_fill_(mask, 1)
    denormalized_x.masked_fill_(~mask, 0)

    spikes = spikegen.rate(denormalized_x.float(), num_steps=num_steps)

    return spikes
