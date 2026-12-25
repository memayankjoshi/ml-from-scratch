# ML from Scratch

Machine learning models and small systems written from scratch, mostly in NumPy. The goal is to see how each method works by writing out its math in code, not to replace scikit-learn.

## What's inside

| Folder | What it has |
|---|---|
| `classic-ml/` | Linear and logistic regression, naive Bayes, KNN, decision tree, random forest, AdaBoost, k-means (with k-means++) |
| `micrograd/` | A small autograd engine and a tiny neural net on top of it. Follows Andrej Karpathy's micrograd lecture. |
| `tokenizer/` | A simple word-level tokenizer and a byte-pair encoding (BPE) tokenizer with tests, both run on `the-verdict.txt` |

## Run it

Install the basics and open the notebooks in Jupyter:

```bash
pip install numpy scikit-learn jupyter
jupyter notebook
```
