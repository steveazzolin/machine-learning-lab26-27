# LAB4 – PyTorch and Neural Networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/steveazzolin/machine-learning-lab26-27/blob/master/notebooks/LAB4_pytorch/main.ipynb)

**Notebook:** [`main.ipynb`](main.ipynb) · **Slides:** [`pytorch.pdf`](../../slides/pdfs/pytorch.pdf)

This lab is a hands-on introduction to neural networks with [PyTorch](https://pytorch.org/). On an image classification task, **CIFAR-10**, we train networks of increasing complexity from scratch: a Multi-Layer Perceptron, a convolutional network (LeNet-5), and a regularized version of it, whose hyperparameters we tune with [Optuna](https://optuna.org/). Finally, we see how modern computer vision works: instead of training from scratch, we reuse a **Vision Transformer** pre-trained on 142 million images, and beat all our networks with a simple linear classifier on top of it.

The goal is to build an *intuition* of what PyTorch lets us do: represent data, define models and train them. A rigorous treatment of deep learning is the subject of the *Deep Learning* course.

---

## How to Run It

* **Google Colab:** click on the badge above and run the cells from the top. Select a GPU first: *Runtime → Change runtime type → T4 GPU*. PyTorch and `transformers` are pre-installed on Colab; the notebook installs `torchsummary` and `optuna` by itself.
* **Locally:** follow the [Getting Started](../../README.md#getting-started) section of the main README, then open `notebooks/LAB4_pytorch/main.ipynb` from Jupyter. A CUDA GPU is recommended: without it the notebook runs on the CPU, but training and, above all, the feature extraction with the Vision Transformer are much slower.

This notebook does not need any other file of the repository, but it needs an Internet connection:

* the first run downloads **CIFAR-10** (about 170 MB) into `data/`, next to the notebook (ignored by git);
* the last section downloads the **DINOv2** weights (about 90 MB) from the [Hugging Face Hub](https://huggingface.co/facebook/dinov2-small). The warning about unauthenticated requests can be ignored.

---

## The Data: CIFAR-10

<img src="https://pytorch.org/tutorials/_images/cifar10.png" height="200" />

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) contains 60000 colour images of $32 \times 32$ pixels (tensors of shape $3 \times 32 \times 32$), from 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

* **Training set** (45000 images): to fit the parameters of the networks.
* **Validation set** (5000 images, held out from the original training set): to monitor training and choose hyperparameters.
* **Test set** (10000 images): used **only at the end**, to estimate how well the final models generalize.

The images are normalized channel-wise with the mean and standard deviation of the training set. Since CIFAR-10 is small, the notebook moves the whole dataset to the GPU once, instead of converting the images one by one on the CPU at every epoch.

---

## What You Will Learn

### 1. PyTorch Basics and the Multi-Layer Perceptron (MLP)

* Select the **device** (`cuda` or `cpu`) and set the random seeds for reproducibility.
* Load the data with `torchvision.datasets` and iterate over mini-batches with a `DataLoader`.
* Define a model by subclassing `nn.Module` (layers in `__init__`, computation in `forward`), and count its parameters with `torchsummary`.
* The ingredients of training:
  * the **cross-entropy loss** (`nn.CrossEntropyLoss`), which takes the raw scores of the network (the *logits*) and applies the softmax internally;
  * the **Adam** optimizer, and how it differs from plain SGD;
  * the **training loop**: forward pass, loss, `loss.backward()`, `optimizer.step()`, repeated for several *epochs*, with `model.train()` / `model.eval()` and `torch.no_grad()`.
* Evaluate the model with the metrics of [LAB1](../LAB1_sklearn/): accuracy, top-2 accuracy, `classification_report` and the **confusion matrix**.

### 2. Convolutional Neural Networks: LeNet-5

* **Convolutional layers** (kernel size, stride, padding) and **max pooling** layers.
* **LeNet-5** ([LeCun et al., 1998](https://doi.org/10.1109/5.726791)), adapted to RGB images, with ReLU activations and max pooling. How to compute the size of the feature maps, $H_{out} = (H_{in} - K + 2P)/S + 1$, to connect the convolutional part to the fully connected one.
* With about 28 times fewer parameters than the MLP (62k vs. 1.7M), LeNet-5 is more accurate.
* **Reading the learning curves:** the training loss keeps decreasing while the validation loss starts to increase. The network is **overfitting**.

### 3. Fighting Overfitting: Dropout and Batch Normalization

* **Dropout:** randomly switch off units during training, and how PyTorch rescales the activations so that training and test behave the same in expectation.
* **Batch Normalization:** normalize the activations with the statistics of the mini-batch during training and with running averages at test time. Another reason why `model.eval()` is essential.
* Comparing the learning curves: the regularized network no longer overfits, and is more accurate on the test set even though its *training* loss is higher.

### 4. Hyperparameter Optimization with Optuna

* Which knobs to tune: learning rate, batch size, dropout probability, weight decay, ...
* An Optuna *study* with the **TPE sampler** (Bayesian optimization) that maximizes the macro $F_1$ score on the **validation set**. The test set is never used to make decisions.
* The best hyperparameters depend on the training budget: with only 5 epochs per trial, the network has no time to overfit and the search prefers a small dropout.

### 5. Modern Vision: Foundation Models

* The **Vision Transformer (ViT)**: the image is split into patches, which are processed like the words of a sentence, with patch and position embeddings, a [CLS] token and **self-attention**. Its weaker inductive bias with respect to CNNs is why it needs to be pre-trained on a lot of data.
* Load **DINOv2** ViT-S/14 (22M parameters, pre-trained by Meta on 142 million images *without labels*) from the Hugging Face Hub with `transformers`.
* Resize and normalize the images as the pretrained model expects, and extract the [CLS] features (384 numbers per image) with the **frozen** network, in half precision.
* **t-SNE** (see [LAB2](../LAB2_unsupervised/)) of raw pixels vs. DINOv2 features: the classes are mixed in pixel space, but well separated in feature space.
* **Linear probing:** a logistic regression (scikit-learn) on top of the features, with its regularization chosen on the validation set.

### What to Expect

Test accuracy obtained by the notebook on a Colab T4 GPU (your numbers may differ slightly):

| Model | Trained parameters | Test accuracy |
|---|---|---|
| MLP | 1.7M | ≈ 51% |
| LeNet-5 | 62k | ≈ 63% |
| LeNet-5 + Batch Normalization + Dropout | 62k | ≈ 66% |
| DINOv2 ViT-S/14 (frozen) + linear probe | 3.9k | ≈ 98% |

---

## Take-home Exercises (*non-mandatory*)

As a self-assessment exercise, solve an image classification task end-to-end with PyTorch:

1. Choose a dataset (see below).
2. Design an appropriate neural network.
3. Train it, and look at the training and validation curves.
4. Tune its hyperparameters (e.g., with Optuna).
5. Evaluate it on the test set, only once at the end.
6. Compare it with a linear probe on DINOv2 features. Grayscale images must first be turned into 3-channel ones, e.g. with `images.repeat(1, 3, 1, 1)`.

Suggested datasets, all available in [`torchvision.datasets`](https://docs.pytorch.org/vision/stable/datasets.html):

* [MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html): handwritten digits, $1 \times 28 \times 28$ grayscale images, 10 classes.
* [Fashion-MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html): clothing items, same format as MNIST, 10 classes.
* [EMNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.EMNIST.html) (`split="letters"`): handwritten letters, 26 classes. The labels go from 1 to 26: subtract 1 before computing the loss.
* [CIFAR-100](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR100.html): like CIFAR-10, but with 100 classes. Build a deeper network.

More exercises on the notebook:

* Run the Optuna search with a longer training budget per trial (e.g., 15 epochs): does it choose a larger dropout?
* **Fine-tune** the ViT instead of freezing it: add a `nn.Linear(384, 10)` head on top of `pooler_output` and train the whole network with a small learning rate (e.g., `1e-5`) for one or two epochs.
* Log your runs to [Weights & Biases](https://wandb.ai/) (see *For you at home* at the end of the notebook), e.g. all the trials of an Optuna study, and compare them in a single dashboard.

---

## References

* [PyTorch tutorials](https://docs.pytorch.org/tutorials/), [PyTorch](https://docs.pytorch.org/docs/stable/) and [torchvision](https://docs.pytorch.org/vision/stable/) documentation
* A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, Tech. Report 2009 ([CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html))
* Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, *Gradient-based learning applied to document recognition*, Proceedings of the IEEE 1998 ([doi](https://doi.org/10.1109/5.726791))
* D. P. Kingma and J. Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015 ([arXiv](https://arxiv.org/abs/1412.6980))
* N. Srivastava et al., *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, JMLR 2014 ([paper](https://jmlr.org/papers/v15/srivastava14a.html))
* S. Ioffe and C. Szegedy, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*, ICML 2015 ([arXiv](https://arxiv.org/abs/1502.03167))
* S. Santurkar et al., *How Does Batch Normalization Help Optimization?*, NeurIPS 2018 ([arXiv](https://arxiv.org/abs/1805.11604))
* T. Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019 ([arXiv](https://arxiv.org/abs/1907.10902), [docs](https://optuna.readthedocs.io/))
* A. Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021 ([arXiv](https://arxiv.org/abs/2010.11929))
* M. Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024 ([arXiv](https://arxiv.org/abs/2304.07193), [model](https://huggingface.co/facebook/dinov2-small))
* [Hugging Face Transformers](https://huggingface.co/docs/transformers/) and [Weights & Biases](https://docs.wandb.ai/) documentation
