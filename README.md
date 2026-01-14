# task-type-classifier

## Overview

A minimal, modular AI classifier that identifies the type of sentence or argument being submitted (question, command, statement, or opinion).  
This is the Week 2 foundational component for a larger AI system.

## Setup

To create and activate the virtual environment and install dependencies:

```powershell
.\setup_env.ps1
```

## Running Tests

To run the test suite:

```powershell
.\run_tests.ps1
```

## Notebooks

To launch Jupyter Lab inside the project environment:

```powershell
.\start_notebook.ps1
```

## Project Structure

- `src/task_type_classifier/` – source code
  - `classifier.py` – contains both rule-based and ML classifiers
  - `core.py` – unified interface for classification
  - `utils.py` – helper functions
- `tests/` – test suite for both classifiers
- `notebooks/` – exploratory notebooks
- `data/` – project-specific datasets (not synced)
- `scripts/` – helper scripts (per-project)

## ML Classifier (Week 2 Extension)

This project now includes a trained machine learning model using scikit-learn to classify task types.

### Features

- TF-IDF vectorisation
- Logistic Regression (swappable with Linear SVM)
- Train/test split
- Accuracy and F1 score metrics
- Confusion matrix
- Modular pipeline structure

### Usage

To run the demo comparing rule-based and ML classifiers:

```powershell
python main.py
```

### Requirements

Add to `requirements.txt`:

```
scikit-learn
numpy
```

## Version

This project follows semantic versioning. Current version: **0.2.0**
