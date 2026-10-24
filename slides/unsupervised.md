---
title:
- Machine Learning
subtitle:
- Laboratory on Unsupervised Learning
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

Open `unsupervised-lab-CS.ipynb` from the [Google Drive folder](https://drive.google.com/drive/folders/1hRpJrQ8WBvwqVES8EOE7X4f7f3JVQ6dW), or scan the QR code.

![QR code to the Google Drive folder](imgs/qr_unsupervised.pdf){ height=1.5in }

No local installation required.

---

# Preliminaries (on your PC)

1. Clone the repository:
   [github.com/steveazzolin/machine-learning-lab26-27](https://github.com/steveazzolin/machine-learning-lab26-27)
2. Install the requirements:

```bash
pip install -r requirements.txt
```

3. Open `notebooks/LAB3_unsupervised/unsupervised-lab-CS.ipynb`:

```bash
jupyter-notebook
```

---

# A Quick Refresh: Unsupervised Learning

No labels: discover structure in the data.

* **Clustering**: group similar examples
  * K-means, GMM, DBSCAN

* **Dimensionality reduction**: find a low-dimensional view
  * PCA, t-SNE, UMAP

---

# K-means

1. Initialize $k$ cluster means $\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_k$
2. Repeat until nothing changes:
   * assign each example to the **nearest** mean
   * recompute each **mean**

---

# K-means: the Objective

Minimize the **sum of squared errors** (`inertia`):

$$
E = \sum_{i=1}^{k} \sum_{\mathbf{x} \in D_i} \|\mathbf{x} - \boldsymbol{\mu}_i\|^2
$$

\vspace{1em}

Fast and simple, but:

* $k$ must be given
* clusters are assumed **spherical**

---

# How Many Clusters? The Elbow

Plot $E$ for increasing $k$.

Pick the $k$ after which $E$ stops decreasing much.

\vspace{1em}

Often **ambiguous**: several candidate "elbows".

---

# How Many Clusters? The Silhouette

For each example $i$:

* $a_i$: mean distance to its **own** cluster
* $b_i$: mean distance to the **nearest other** cluster

$$
s_i = \frac{b_i - a_i}{\max(a_i, b_i)} \in [-1, 1]
$$

Pick the $k$ with the **highest** average $s_i$.

---

# Gaussian Mixture Models (GMM)

A mixture of $k$ Gaussians, each with its own mean and covariance.

* **Soft** assignments: a probability for each cluster
* **Elliptical** clusters (`covariance_type`)

Fitted with **Expectation-Maximization**:

* **E-step**: probability of each example under each Gaussian
* **M-step**: re-estimate the Gaussians with these weights

---

# DBSCAN

Clusters are **dense regions**.

* `eps`: radius of the neighbourhood
* `min_samples`: points needed to be a *core* point

\vspace{1em}

* No $k$ needed
* Any shape
* Isolated points are **noise** (`-1`)

---

# Clustering: Same Data, Three Methods

![](imgs/clustering_comparison.pdf){ width=100% }

Grey: points labelled as noise by DBSCAN.

---

# Principal Component Analysis (PCA)

Project on the directions of **maximum variance**.

* Components: eigenvectors of the covariance matrix
* `explained_variance_ratio_`: how many components to keep

\vspace{1em}

**Linear**, deterministic, fast, has `transform`.

---

# t-SNE

**Non-linear**, for *visualization*: neighbours stay neighbours.

1. Neighbour probabilities $p_{ij}$ in the original space (Gaussian, `perplexity`)
2. Neighbour probabilities $q_{ij}$ in the 2D map (Student-t)
3. Move the 2D points to minimize $KL(P \,\|\, Q)$

---

# UMAP

Same goal as t-SNE, built on a **$k$-nearest-neighbour graph** ([McInnes et al., 2018](https://arxiv.org/abs/1802.03426)).

* `n_neighbors`: local vs. global view
* `min_dist`: how tightly points are packed

\vspace{1em}

Faster than t-SNE, and it has `transform`.

---

# PCA vs. t-SNE vs. UMAP

![](imgs/digits_embeddings.pdf){ width=100% }

Handwritten digits ($8 \times 8$ pixels), coloured by the true digit.

---

# PCA vs. t-SNE vs. UMAP

|  | PCA | t-SNE | UMAP |
|---|---|---|---|
| Mapping | linear | non-linear | non-linear |
| Preserves | global | local | local, some global |
| Deterministic | yes | no | no |
| New data | `transform` | refit | `transform` |
| Speed | fast | slow | fast |

---

# Handle with Care

A t-SNE or UMAP map is **not** a normal scatter plot:

* **Cluster sizes** mean nothing
* **Distances between clusters** mean (almost) nothing
* **Clusters** can be an artifact: try several settings and seeds

Use them to **explore**, not as evidence.

---

# Lab Outline

1. **Clustering** on synthetic data
   * K-means, elbow, silhouette
   * GMM, DBSCAN
2. **Dimensionality reduction** on the Wine dataset
   * PCA, t-SNE, UMAP

---

# Take-home Exercise

On a dataset of your choice:

1. Visualize it with PCA, t-SNE and UMAP.
2. Cluster it with K-means, GMM and DBSCAN.
3. Choose $k$ with the elbow and the silhouette.
4. Compare, and **explore other methods** in scikit-learn.

---

# Suggested Datasets

1. [Iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)
2. [Mall Customers](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
3. [Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
4. [MNIST](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html)
5. [Fashion MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html)

*Tip:* on MNIST, time PCA, t-SNE and UMAP.
