# Slides for the Labs

The slides of each lab are written in Markdown and compiled to PDF ([LaTeX Beamer](https://ctan.org/pkg/beamer)) with [pandoc](https://pandoc.org/). The compiled PDFs are in [`pdfs/`](pdfs/).

| Lab | Source | PDF |
|-----|--------|-----|
| [LAB1 – Scikit-learn](../notebooks/LAB1_sklearn/) | [`sklearn.md`](sklearn.md) | [`pdfs/sklearn.pdf`](pdfs/sklearn.pdf) |
| [LAB2 – Unsupervised Learning](../notebooks/LAB2_unsupervised/) | [`unsupervised.md`](unsupervised.md) | [`pdfs/unsupervised.pdf`](pdfs/unsupervised.pdf) |
| [LAB3 – Reinforcement Learning](../notebooks/LAB3_RL/) | [`reinforcement_learning.md`](reinforcement_learning.md) | [`pdfs/reinforcement_learning.pdf`](pdfs/reinforcement_learning.pdf) |
| [LAB4 – PyTorch and Neural Networks](../notebooks/LAB4_pytorch/) | [`pytorch.md`](pytorch.md) | [`pdfs/pytorch.pdf`](pdfs/pytorch.pdf) |

## Folder Content

| Path | Description |
|------|-------------|
| `*.md` | Slide sources. The YAML header sets title, authors and Beamer theme; each `#` heading starts a new slide and `---` separates slides |
| `preamble.tex` | LaTeX packages and settings included in every presentation |
| `imgs/` | Figures, logos and QR codes used in the slides |
| `pdfs/` | Compiled presentations |
| `build-slides.sh` | Helper script to compile one presentation |

## Generate the Slides

Make sure you have [pandoc](https://pandoc.org/) and [LaTeX](https://www.latex-project.org/) installed (the output of these commands depends on the version you have installed):

```sh
pandoc --version
pdflatex --version
```

Then, **from this folder**, use `build-slides.sh` with the name of the slides you want to generate (without the extension):

```sh
./build-slides.sh sklearn          # → pdfs/sklearn.pdf
```

This is equivalent to running pandoc directly:

```sh
pandoc sklearn.md --include-in-header=preamble.tex -t beamer -o pdfs/sklearn.pdf
```

Once the slides have been generated, you can open them with your favourite document viewer (for instance [Zathura](https://pwmt.org/projects/zathura/installation/)):

```sh
zathura pdfs/sklearn.pdf
```
