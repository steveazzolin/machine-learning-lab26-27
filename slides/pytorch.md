---
title:
- Machine Learning
subtitle:
- Laboratory on PyTorch and Neural Networks
aspectratio:
- 43
institute:
- University of Trento
author:
- \href{https://samuelebortolotti.github.io/}{Samuele Bortolotti}
- \href{https://steveazzolin.github.io/}{Steve Azzolin}
date:
- 2026-2027
lang: en
section-titles:
- false
theme:
- Copenhagen
colortheme:
- default
navigation:
- horizontal
logo:
- imgs/unitn.pdf
fontsize:
- 10mm

---

# Set-up on Google Colab

Open the notebook on [Google Colab](https://colab.research.google.com/drive/1a5CCoWON-QLYj-mejnChrHOCztTzsz7F), or scan the QR code.

![QR code to open the notebook on Colab](imgs/qr_pytorch.pdf){ height=1.5in }

Make sure to set the **runtime type to T4 GPU**
(*Runtime* $\to$ *Change runtime type*).

---

# Preliminaries (on your PC)

1. Clone the repository:
   [github.com/steveazzolin/machine-learning-lab26-27](https://github.com/steveazzolin/machine-learning-lab26-27)
2. Install the requirements:

```bash
pip install -r requirements.txt
```

3. Open `notebooks/LAB4_pytorch/main.ipynb`:

```bash
jupyter-notebook
```

---

# Lab Outline

1. **PyTorch** basics on CIFAR-10
   * train / validation / test splits
2. Networks trained **from scratch**
   * MLP and CNN (LeNet-5)
   * dropout and batch normalization against overfitting
3. **Hyperparameter optimization** with Optuna
4. **Foundation models**
   * linear probing of a pretrained ViT (DINOv2)

---

# Take-home Exercise

As a self-assessment exercise, complete a classification task using **PyTorch**:

1. Choose a dataset.
2. Design an appropriate Neural Network.
3. Train and tune the network (visualize the train and val curves).
4. Perform hyperparameter optimization.
5. Evaluate the model on the test set.
6. Compare it with a **linear probe** on DINOv2 features.

---

# Suggested Datasets: MNIST

Handwritten digits: *1×28×28 grayscale* images. It has *10* classes (digits from 0 to 9).

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()

trainset = datasets.MNIST(root="./data",
    train=True, download=True, transform=transform)
testset  = datasets.MNIST(root="./data",
    train=False, download=True, transform=transform)
```

---

# Suggested Datasets: Fashion-MNIST

Clothing items, same format as MNIST. It has *10* classes.

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()

trainset = datasets.FashionMNIST(root="./data",
    train=True, download=True, transform=transform)
testset  = datasets.FashionMNIST(root="./data",
    train=False, download=True, transform=transform)
```

---

# Suggested Datasets: EMNIST

An extension of MNIST with handwritten letters. The `letters` split has *26* classes (labels from 1 to 26).

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()

trainset = datasets.EMNIST(root="./data",
    split="letters", train=True,
    download=True, transform=transform)
testset  = datasets.EMNIST(root="./data",
    split="letters", train=False,
    download=True, transform=transform)
```

---

# Suggested Datasets: CIFAR-100

Natural RGB images: *3×32×32*. Same format as the CIFAR-10 dataset of the lab, but with *100* classes.

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()

trainset = datasets.CIFAR100(root="./data",
    train=True, download=True, transform=transform)
testset  = datasets.CIFAR100(root="./data",
    train=False, download=True, transform=transform)
```

**Suggestion**: build a deeper network (more layers).
