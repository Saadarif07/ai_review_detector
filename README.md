# ReviewGuard AI: Product Review Authenticity & Rating Integrity Analyzer

A 5th-semester BS Artificial Intelligence project built with **PyTorch (ANN / Multi-Layer Perceptron)**, **scikit-learn**, and **Streamlit** to detect suspicious/fake product reviews and quantify rating integrity impact.

## Folder Structure

```text
ann_project/
├── app.py                # 3-tab interactive Streamlit UI
├── features.py           # TF-IDF + Behavioral feature engineering & dataset generator
├── model.py              # PyTorch ReviewGuardANN (Linear -> BatchNorm -> ReLU -> Dropout -> Sigmoid)
├── train.py              # Leakage-free training, Logistic Regression baseline, & ablation study
├── requirements.txt      # Python dependencies
├── data/                 # Auto-created sample_reviews.csv (if no custom CSV is supplied)
└── artifacts/            # Saved model weights, preprocessing pipeline, and evaluation metrics
```

## Quick Start

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Or run `streamlit run app.py` directly—if trained artifacts are missing, the app automatically generates the built-in sample dataset and trains the ANN + baseline on first launch.
