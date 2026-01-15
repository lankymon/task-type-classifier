# **task-type-classifier**

A modular text‑classification project that identifies the type of user input — **question**, **command**, **statement**, or **opinion** — using both rule‑based logic and a scikit‑learn machine‑learning model.

---

## **Setup**

Create and activate the virtual environment, then install dependencies:

```powershell
.\setup_env.ps1
```

---

## **Running Tests**

Execute the full test suite:

```powershell
.\run_tests.ps1
```

---

## **Notebooks**

Launch Jupyter Lab inside the project environment:

```powershell
.\start_notebook.ps1
```

---

## **Project Structure**

```
task-type-classifier/
│
├── src/task_type_classifier/
│   ├── classifier.py      # rule-based + ML classifiers
│   ├── core.py            # unified classification interface
│   └── utils.py           # helper utilities
│
├── tests/                 # test suite
├── notebooks/             # exploratory analysis + prototyping
├── data/                  # datasets (ignored in Git)
├── scripts/               # helper scripts
├── week3_classifier.py    # standalone ML demo (Week 3 deliverable)
│
├── main.py                # demo entry point
├── requirements.txt
└── README.md
```

---

## **Machine Learning Classifier (Week 3)**

The project now includes a scikit‑learn pipeline that classifies text using TF‑IDF features and Logistic Regression.

### **Features**

- TF‑IDF vectorisation
- Logistic Regression (easily swapped for Linear SVM)
- Train/test split
- Accuracy + F1 score
- Confusion matrix
- Clean, modular pipeline design

### **Demo**

Run the main project demo:

```powershell
python main.py
```

Run the standalone Week 3 ML artefact:

```powershell
python week3_classifier.py
```

---

## **Requirements**

Add the following to `requirements.txt`:

```
scikit-learn
numpy
```

---

## **Version**

This project follows semantic versioning.  
Current version: **0.2.0**
