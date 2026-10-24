# LAB1 – Scikit-learn and Supervised Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/steveazzolin/machine-learning-lab26-27/blob/master/notebooks/LAB1_sklearn/main.ipynb)

**Notebook:** [`main.ipynb`](main.ipynb) · **Slides:** [`sklearn.pdf`](../../slides/pdfs/sklearn.pdf)

This lab is a hands-on introduction to Machine Learning in Python with [scikit-learn](https://scikit-learn.org/). We first train classic supervised classifiers on synthetic 2D data, so we can *see* what they learn. Then we work through a full workflow on a real dataset. At the end we compare our hand-made models with two recent alternatives: a tabular foundation model and an AutoML system.

---

## How to Run It

* **Google Colab:** click on the badge above and run the cells from the top. The first code cell clones this repository and copies the `data/` and `utils/` folders next to the notebook.
* **Locally:** follow the [Getting Started](../../README.md#getting-started) section of the main README, then open `notebooks/LAB1_sklearn/main.ipynb` from Jupyter. The first cell finds `utils/` already in place and does nothing.

The notebook reads files through relative paths (`data/...`, `utils/...`), so it must be run from this folder.

---

## What You Will Learn

### 1. 🔵 Supervised Learning on Synthetic Data

We generate simple 2D datasets with the helpers in `utils/lib.py`. These are points inside and outside a circle, which no straight line can separate. On them we train:

* **SVM with a linear kernel:** a straight-line decision boundary, its *margin* and its *support vectors*, and why it fails on this data.
* **Feature mapping:** we map the points to a 3D space $(x_0^2, x_0x_1, x_1^2)$, where a plane *can* separate them, and then look at the resulting surface.
* **SVM with a polynomial kernel:** the same result without computing the mapping explicitly (the *kernel trick*).
* **Decision Trees:** axis-aligned splits, and how to plot the learned tree to read its decision rules (an *interpretable* model).
* **Random Forests:** an ensemble of trees trained on random subsets of data and features.

### 2. K-fold Cross-Validation

Why a single train/test split is not enough to choose hyperparameters. How **K-fold** (and **stratified K-fold**) cross-validation works, step by step (see the figures in `img/kfold/`), with `cross_val_score`.

### 3. 🗂 Know Your Data: a Full ML Workflow

A real task on the [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) dataset: *is this red wine good* (quality > 6.5) *or bad?*

1. **Explore** the data with `pandas` (`head`, `info`, `describe`) and `seaborn` plots.
2. **Preprocess:** binarize the target, encode the labels, split into train/test and standardize the features.
3. **Train** an SVM, and find out that a high *accuracy* can hide a useless model when the classes are **unbalanced**.
4. **Evaluate** properly: precision, recall, $F_1$ score, `classification_report` and the **confusion matrix**.
5. **Fix it:** class-weighted SVM (`class_weight="balanced"`), Random Forests, and hyperparameter search with `HalvingGridSearchCV`.

### 4. 🧠 Tabular Foundation Models: TabPFN

[TabPFN](https://github.com/PriorLabs/tabpfn) is a Transformer pre-trained once on millions of synthetic tables. It classifies a new dataset in a single forward pass, without any training on it: the training rows work as the *prompt*. We apply it to the same wine split and compare it with the models above.

* It needs `torch` and `tabpfn` (`pip install tabpfn`, already in `requirements.txt`; on Colab the notebook installs it).
* It is much faster on a GPU (on Colab: *Runtime → Change runtime type → T4 GPU*), but it also runs on CPU.
* The notebook uses the openly available **TabPFN-2** weights. The newest releases require a free PriorLabs account and a `TABPFN_TOKEN`.

### 5. 🤖 Automated Machine Learning: auto-sklearn

[auto-sklearn](https://automl.github.io/auto-sklearn/) searches over preprocessing, models and hyperparameters (the *CASH* problem) with Bayesian optimization, and returns an ensemble of the best pipelines.

* auto-sklearn only supports **Python ≤ 3.9** and **Linux** (on Windows use [WSL](https://learn.microsoft.com/en-us/windows/wsl/install)). It is therefore **not** in `requirements.txt`.
* The notebook creates a separate Python 3.9 environment (`askl-env/`) with [uv](https://docs.astral.sh/uv/). It writes the data split to `autosklearn_data/`, runs auto-sklearn there as a script (`run_autosklearn.py`) and reads the predictions back. These generated files are ignored by git.
* The time budget (in seconds) is the argument of the script: try different values and see how the result changes.

---

## Folder Content

| Path | Description |
|------|-------------|
| `main.ipynb` | The lab notebook |
| `utils/lib.py` | Helpers to generate the synthetic datasets (`generate_data`, `generate_data_bivariate`) and to plot data, decision surfaces (2D and 3D) and SVM margins |
| `data/winequality-red.csv`, `data/winequality-white.csv` | [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) datasets (`;`-separated). The red one is used in the notebook; the white one is for practice |
| `data/winequality.names` | Description of the Wine Quality features |
| `data/glass.csv` | [Glass Identification](https://archive.ics.uci.edu/dataset/42/glass+identification) dataset, for practice |
| `img/` | Figures shown in the notebook (K-fold cross-validation steps, validation) |

---

## Take-home Exercise (*non-mandatory*)

As a self-assessment exercise, solve a classification task end-to-end with scikit-learn:

1. Choose a dataset, e.g. from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/): [Spambase](https://archive.ics.uci.edu/dataset/94/spambase), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), [Abalone](https://archive.ics.uci.edu/dataset/1/abalone), or the `glass` / white wine datasets in `data/`.
2. Train and tune several classifiers (Decision Tree, Random Forest, SVM) with cross-validation.
3. Evaluate them on the test set (accuracy, precision, recall, $F_1$) and compare them.
4. Compare your best model with TabPFN and auto-sklearn. Does AutoML beat your hand-tuned model? With which time budget? Which pipelines end up in its final ensemble (`leaderboard()`)?

---

## References

* [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
* [NumPy](https://numpy.org/doc/), [pandas](https://pandas.pydata.org/docs/), [Matplotlib](https://matplotlib.org/stable/users/index.html), [seaborn](https://seaborn.pydata.org/) documentation
* [The Python Tutorial](https://docs.python.org/3/tutorial/) and [learnpython.org](https://www.learnpython.org/), if you are new to Python
* N. Hollmann et al., *Accurate predictions on small data with a tabular foundation model*, Nature 2025 ([doi](https://doi.org/10.1038/s41586-024-08328-6))
* M. Feurer et al., *Efficient and Robust Automated Machine Learning*, NeurIPS 2015 ([paper](https://papers.nips.cc/paper/5872-efficient-and-robust-automated-machine-learning))
