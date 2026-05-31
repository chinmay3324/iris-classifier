# Iris Classifier (Decision Tree)

## Overview

End-to-end ML example that builds a decision-tree classifier on the classic Iris dataset using scikit-learn.

## Quick start

```bash
git clone https://github.com/I/iris-classifier.git
cd iris-classifier
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/train.py
```

## Project structure

```text
iris-classifier/
├── README.md
├── requirements.txt
├── notebooks/
│   └── iris_model.ipynb
├── src/
│   └── train.py
├── tests/
│   └── test_train.py
└── outputs/
```

## Tests

Example test: check that model accuracy is at least 0.9.
