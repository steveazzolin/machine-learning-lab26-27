# Machine Learning for Master's in CS and AIS at University of Trento

Official repository for the lab sessions of the *Machine Learning* course (Academic Year 2026/2027), taught by Prof. Andrea Passerini at the University of Trento.

Each lab is a self-contained [Jupyter notebook](https://jupyter.org/) that mixes explanations, code and exercises. You can run it either **in the cloud with Google Colab** (nothing to install) or **on your own machine** after cloning this repository.

---

## Labs

| Lab | Topics | Notebook | Colab | Slides |
|-----|--------|----------|-------|--------|
| [LAB1 – Scikit-learn](notebooks/LAB1_sklearn/) | SVMs, kernels, decision trees, random forests, cross-validation, a full ML workflow, TabPFN, auto-sklearn | [`main.ipynb`](notebooks/LAB1_sklearn/main.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/steveazzolin/machine-learning-lab26-27/blob/master/notebooks/LAB1_sklearn/main.ipynb) | [PDF](slides/pdfs/sklearn.pdf) |
| [LAB2 – Unsupervised Learning](notebooks/LAB2_unsupervised/) (CS) | K-means, GMMs, DBSCAN, PCA, t-SNE, UMAP | [`unsupervised-lab-CS.ipynb`](notebooks/LAB2_unsupervised/unsupervised-lab-CS.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/steveazzolin/machine-learning-lab26-27/blob/master/notebooks/LAB2_unsupervised/unsupervised-lab-CS.ipynb) | [PDF](slides/pdfs/unsupervised.pdf) |
| [LAB2 – Unsupervised Learning](notebooks/LAB2_unsupervised/) (AIS) | K-means, GMMs, DBSCAN, PCA, t-SNE | [`unsupervised-lab-AIS.ipynb`](notebooks/LAB2_unsupervised/unsupervised-lab-AIS.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/steveazzolin/machine-learning-lab26-27/blob/master/notebooks/LAB2_unsupervised/unsupervised-lab-AIS.ipynb) | [PDF](slides/pdfs/unsupervised.pdf) |
| [LAB3 – Reinforcement Learning](notebooks/LAB3_RL/) | SARSA, Q-learning, Deep Q-learning, World Models | [`main.ipynb`](notebooks/LAB3_RL/main.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/steveazzolin/machine-learning-lab26-27/blob/master/notebooks/LAB3_RL/main.ipynb) | [PDF](slides/pdfs/reinforcement_learning.pdf) |
| [LAB4 – PyTorch and Neural Networks](notebooks/LAB4_pytorch/) | MLPs, CNNs (LeNet-5), dropout, batch normalization, hyperparameter search with Optuna, Vision Transformers (DINOv2) | [`main.ipynb`](notebooks/LAB4_pytorch/main.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/steveazzolin/machine-learning-lab26-27/blob/master/notebooks/LAB4_pytorch/main.ipynb) | [PDF](slides/pdfs/pytorch.pdf) |

Every lab folder has its own `README.md` describing the content of the notebook, the files it uses and the take-home exercises.

---

## Repository Structure

```
machine-learning-lab26-27/
├── README.md               ← you are here
├── requirements.txt        ← Python packages for all the labs
├── notebooks/
│   ├── LAB1_sklearn/
│   │   ├── main.ipynb      ← the notebook
│   │   ├── data/           ← datasets (wine quality, glass)
│   │   ├── img/            ← figures shown in the notebook
│   │   └── utils/lib.py    ← plotting and data-generation helpers
│   ├── LAB2_unsupervised/
│   │   ├── unsupervised-lab-CS.ipynb
│   │   ├── unsupervised-lab-AIS.ipynb
│   │   ├── data/           ← wine dataset
│   │   ├── img/            ← figures shown in the notebooks
│   │   └── utils/plot_utils.py
│   ├── LAB3_RL/
│   │   └── main.ipynb      ← self-contained, Gymnasium provides the environment
│   └── LAB4_pytorch/
│       ├── main.ipynb      ← torchvision downloads CIFAR-10
│       └── img/            ← figures shown in the notebook
└── slides/                 ← Markdown sources and PDFs of the lab slides
```

Each notebook only uses the files of its own folder (with paths such as `data/...` and `utils/...`), so it must be run **from inside that folder**. Jupyter does this automatically when you open the notebook from its file browser.

---

## Getting Started

### Option 1: Google Colab (no installation)

Click on the **Open in Colab** badge of the lab in the table above. The notebook opens in your browser, running on a free Google machine.

* The first code cell of each notebook downloads the material it needs (datasets, helper functions) from this repository, so **run the cells in order**, starting from the top.
* The packages that are not pre-installed on Colab (e.g., `tabpfn`, `optuna`, `umap-learn`) are installed by the notebook itself with `pip`.
* Changes are not saved to this repository: use *File → Save a copy in Drive* to keep your work.
* LAB4, and some sections of the other labs (TabPFN, Deep Q-learning), run much faster on a GPU: *Runtime → Change runtime type → T4 GPU*.

### Option 2: Your Own Machine

You need **Python 3.10 or higher** (3.12 matches Google Colab) and [git](https://git-scm.com/).

1. Clone the repository and move into it:

   ```bash
   git clone https://github.com/steveazzolin/machine-learning-lab26-27.git
   cd machine-learning-lab26-27
   ```

2. Install all the required packages (for every lab) using `pip`, preferably inside a virtual environment (see below):

   ```bash
   pip install -r requirements.txt
   ```

3. Start Jupyter and open the notebook of the lab from the file browser (e.g., `notebooks/LAB1_sklearn/main.ipynb`):

   ```bash
   jupyter lab        # or: jupyter notebook
   ```

4. Run a cell with the **Run** button or with **Shift + Enter**.

When you run the notebook locally, its first cell notices that the material is already there and does not download anything.

> To get the latest version of the material, run `git pull` from the repository folder. If you modified a notebook, save a copy with a different name first, or `git` will complain about conflicting changes.

#### Virtual environment with `venv`

```bash
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

#### Local environment inside the repository with conda (optional)

To keep everything inside the project folder, with its own Python interpreter, you can create a [conda](https://docs.conda.io) environment in `./.venv`:

```bash
conda create -y -p ./.venv --override-channels -c conda-forge python=3.12 pip
./.venv/bin/python -m pip install -r requirements.txt
# On machines with an older NVIDIA driver (e.g., CUDA 12.6), pick the matching PyTorch build:
./.venv/bin/python -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple torch torchvision
conda activate ./.venv      # or, without activating: ./.venv/bin/jupyter lab
```

> The environment contains absolute paths, so it must be re-created (not moved) if the project folder changes location.

> **auto-sklearn** (last section of LAB1) only supports Python ≤ 3.9 and Linux, so it is *not* in `requirements.txt`: the notebook creates a separate environment for it on the fly. See the [LAB1 README](notebooks/LAB1_sklearn/README.md) for details.

---

## Slides

The slides of each lab are written in Markdown and compiled to PDF with [pandoc](https://pandoc.org/) and LaTeX Beamer. The sources and the compiled PDFs are in the [`slides/`](slides/) folder, which also explains how to rebuild them.

---

## Contact

For any issues or questions, you can reach out to:

* Samuele Bortolotti – [samuele.bortolotti@unitn.it](mailto:samuele.bortolotti@unitn.it)
* Steve Azzolin – [steve.azzolin@unitn.it](mailto:steve.azzolin@unitn.it)
