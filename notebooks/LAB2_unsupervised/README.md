# LAB3 – Unsupervised Learning

| Notebook | For | Colab |
|----------|-----|-------|
| [`unsupervised-lab-CS.ipynb`](unsupervised-lab-CS.ipynb) | Computer Science students | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/steveazzolin/machine-learning-lab26-27/blob/master/notebooks/LAB3_unsupervised/unsupervised-lab-CS.ipynb) |
| [`unsupervised-lab-AIS.ipynb`](unsupervised-lab-AIS.ipynb) | Artificial Intelligence Systems students | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/steveazzolin/machine-learning-lab26-27/blob/master/notebooks/LAB3_unsupervised/unsupervised-lab-AIS.ipynb) |

**Slides:** [`unsupervised.pdf`](../../slides/pdfs/unsupervised.pdf)

In unsupervised learning there are **no labels**: the model has to *discover* the structure of the data by itself. This lab covers the two main tasks, both with [scikit-learn](https://scikit-learn.org/):

* **clustering:** group similar examples together;
* **dimensionality reduction:** represent high-dimensional data with a few dimensions, for instance to visualize it.

The two notebooks are identical, except that the **CS** version also has a section on **UMAP**.

---

## How to Run It

* **Google Colab:** click on the badge of your notebook and run the cells from the top. The first code cell clones this repository and copies the `data/` and `utils/` folders next to the notebook. The CS notebook installs `umap-learn` by itself.
* **Locally:** follow the [Getting Started](../../README.md#getting-started) section of the main README, then open the notebook from `notebooks/LAB3_unsupervised/` in Jupyter. The first cell finds `utils/` already in place and does nothing.

The notebooks read files through relative paths (`data/...`, `utils/...`), so they must be run from this folder.

---

## What You Will Learn

### 1. Clustering

* **K-means:** the objective (*inertia*), the algorithm step by step (figures in `img/kmean_steps/`), `k-means++` initialization, and the faster **Mini-Batch K-means**. We compare the two in time and result, and plot the decision regions of the clusters.
* **How many clusters?** Choosing $K$ with the **elbow method** (inertia vs. $K$) and the **silhouette score**.
* **Gaussian Mixture Models (GMMs):** a probabilistic, distribution-based alternative which can find elliptic clusters where K-means fails. We look at the different covariance types (`spherical`, `diag`, `tied`, `full`) and use a GMM as a classifier on the Iris dataset.
* **DBSCAN:** density-based clustering that finds clusters of arbitrary shape (e.g., two concentric circles, where both K-means and GMMs fail) and marks outliers as noise. Try to change `eps` and see what happens.

### 2. Dimensionality Reduction

We use the [Wine](https://archive.ics.uci.edu/dataset/109/wine) dataset (13 chemical features, 3 cultivars):

* **PCA:** the explained variance of each principal component, how many components to keep, and 1D / 2D / 3D projections of the data.
* **t-SNE:** a non-linear method for visualization that preserves *local* neighbourhoods, the role of the `perplexity`, and **how (not) to read a t-SNE plot**: cluster sizes, distances between clusters and axes carry no precise meaning.
* **UMAP** (CS only): a faster non-linear method built on a $k$-nearest-neighbour graph, its hyperparameters (`n_neighbors`, `min_dist`), and how to embed **new** data with `transform`, which t-SNE cannot do.

| | PCA | t-SNE | UMAP |
|---|---|---|---|
| Mapping | linear | non-linear | non-linear |
| Preserves | global structure (variance) | local neighbourhoods | local neighbourhoods, and some global structure |
| New data | `transform` | must be fitted again | `transform` |
| Cost | cheap | expensive | much faster than t-SNE |

---

## Folder Content

| Path | Description |
|------|-------------|
| `unsupervised-lab-CS.ipynb` | Lab notebook for CS students (with UMAP) |
| `unsupervised-lab-AIS.ipynb` | Lab notebook for AIS students |
| `utils/plot_utils.py` | Plotting helpers: synthetic blobs, K-means vs. Mini-Batch K-means, decision boundaries, GMM ellipses, PCA scatter plots |
| `data/wine.csv` | [Wine](https://archive.ics.uci.edu/dataset/109/wine) dataset: the `type` column is the cultivar, the other 13 columns are the features |
| `img/` | Figures shown in the notebooks (`kmean.png`, K-means steps) |

---

## Take-home Exercise (*non-mandatory*)

On a dataset of your choice:

1. Visualize it with PCA, t-SNE and UMAP.
2. Cluster it with K-means, GMMs and DBSCAN.
3. Choose $K$ with the elbow method and the silhouette score.
4. Compare the results, and **explore other methods** available in [scikit-learn](https://scikit-learn.org/stable/modules/clustering.html).

Suggested datasets: [Iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html), [Mall Customers](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python), [Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), [MNIST](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html), [Fashion MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html) (`torchvision` is in `requirements.txt`).

*Tip:* on MNIST, time PCA, t-SNE and UMAP.

---

## References

* [scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html), [Gaussian Mixture Models](https://scikit-learn.org/stable/modules/mixture.html), [Decomposition (PCA)](https://scikit-learn.org/stable/modules/decomposition.html), [Manifold learning (t-SNE)](https://scikit-learn.org/stable/modules/manifold.html)
* L. van der Maaten and G. Hinton, *Visualizing Data using t-SNE*, JMLR 2008 ([paper](https://www.jmlr.org/papers/v9/vandermaaten08a.html))
* M. Wattenberg, F. Viégas and I. Johnson, *How to Use t-SNE Effectively*, Distill 2016 ([article](https://distill.pub/2016/misread-tsne/))
* L. McInnes, J. Healy and J. Melville, *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*, 2018 ([arXiv](https://arxiv.org/abs/1802.03426), [docs](https://umap-learn.readthedocs.io/))
