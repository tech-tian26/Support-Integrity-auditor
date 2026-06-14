# Support Integrity Auditor (SIA)

Support Integrity Auditor (SIA) is an AI-powered enterprise support analytics system that detects **priority mismatches** in customer support tickets. A priority mismatch occurs when the severity inferred from ticket content and operational metadata differs from the priority assigned by a support agent.

Since the dataset does not contain mismatch labels, the system first generates **deterministic pseudo-labels** using multiple independent severity signals and then trains a supervised machine learning model to identify inconsistent ticket prioritization. The solution combines Natural Language Processing (NLP), feature engineering, explainable AI, and an interactive Streamlit dashboard to assist support teams in identifying hidden high-priority incidents and reducing manual audit effort.

---

# Key Features

* Automated pseudo-label generation without manually annotated mismatch labels
* Multi-signal severity inference using rule-based scoring, semantic embeddings, and operational metadata
* XGBoost-based priority mismatch detection
* SentenceTransformer semantic embeddings
* Advanced feature engineering from textual and structured ticket attributes
* SHAP-based explainability for model predictions
* Interactive Streamlit dashboard
* Single-ticket and batch prediction workflows
* Evidence dossier generation for every detected mismatch
* Adversarial testing using synthetic support tickets
* Modular, production-oriented project structure

---

# Architecture

```mermaid
flowchart LR
    A["Raw Ticket Dataset"] --> B["Preprocessing"]
    B --> C["Feature Engineering"]
    C --> D["Severity Signal Generation"]
    D --> E["Pseudo Label Generation"]
    E --> F["TF-IDF + Sentence Embeddings + Metadata"]
    F --> G["SMOTE + Optuna + XGBoost"]
    G --> H["Model Evaluation"]
    G --> I["SHAP Explainability"]
    G --> J["Streamlit Dashboard"]
    I --> K["Evidence Dossiers"]
```

---

# Workflow

1. Load the customer support ticket dataset.
2. Clean and preprocess ticket text.
3. Engineer textual and metadata features.
4. Infer ticket severity using multiple independent severity signals.
5. Generate deterministic pseudo-labels.
6. Train an XGBoost classifier using engineered features.
7. Evaluate the trained model.
8. Generate explainability reports using SHAP.
9. Produce structured evidence dossiers.
10. Launch the interactive Streamlit dashboard for prediction and analysis.

---

# Pseudo-Label Generation Strategy

The dataset contains no ground-truth labels indicating whether a ticket has been assigned an incorrect priority. To overcome this limitation, SIA generates deterministic pseudo-labels by combining multiple independent severity signals without using the assigned priority during inference.

The severity score is computed using:

* **Rule-Based Severity Score (40%)**

  * Critical keywords
  * Escalation phrases
  * Security incidents
  * Payment failures
  * System outages
  * Crashes
  * Data loss
  * Login failures
  * Refund-related issues

* **Semantic Severity Score (40%)**

  * SentenceTransformer embeddings
  * Semantic similarity with severity prototype tickets
  * Model: `sentence-transformers/all-MiniLM-L6-v2`

* **Operational Severity Score (20%)**

  * Resolution time normalization
  * Operational impact estimation

The combined severity score is mapped into one of four severity levels:

* Low
* Medium
* High
* Critical

The inferred severity is then compared with the assigned ticket priority to generate the binary **priority mismatch** label.

---

# Feature Engineering

The project extracts features from both textual content and structured metadata.

### Text Features

* Subject length
* Description length
* Word count
* Character count
* Average word length
* Capital letter ratio
* Exclamation count
* Question mark count

### NLP Features

* Urgency keyword count
* Negative sentiment score
* Escalation phrase indicator
* Security keyword indicator
* Payment keyword indicator
* Outage indicator
* Crash indicator
* Login failure indicator

### Metadata Features

* Resolution time bucket
* Customer tier encoding
* Ticket type encoding
* Ticket channel encoding

---

# Machine Learning Pipeline

### Text Representation

* TF-IDF Vectorization
* SentenceTransformer Embeddings

### Structured Features

* Engineered Numerical Features
* Encoded Categorical Features

### Classifier

* XGBoost

### Hyperparameter Optimization

* Optuna

### Class Imbalance Handling

* SMOTE

### Explainability

* SHAP Global Feature Importance
* SHAP Local Explanations

---

# Ablation Study

The training pipeline automatically evaluates multiple severity inference strategies to analyze the contribution of individual severity signals.

The following configurations are compared:

* Rules Only
* Semantic Only
* Rules + Semantic
* Rules + Resolution
* Semantic + Resolution
* All Signals Combined

The generated comparison report is stored in:

```text
reports/ablation_study.md
```

---

# Tech Stack

### Programming Language

* Python 3.11

### Machine Learning

* Scikit-learn
* XGBoost
* Optuna
* imbalanced-learn

### Natural Language Processing

* Sentence Transformers
* spaCy
* NLTK

### Data Processing

* Pandas
* NumPy

### Explainability

* SHAP

### Visualization

* Plotly
* Matplotlib

### Web Application

* Streamlit

---

# Dataset

This project is built using the **Customer Support Tickets CRM Dataset** available on Kaggle.

Download the dataset from:

https://www.kaggle.com/datasets/ajverse/customer-support-tickets-crm-dataset

Place the downloaded CSV file inside:

```text
data/tickets.csv
```

The preprocessing pipeline automatically recognizes and normalizes the official Kaggle dataset column names into the internal schema. No manual renaming of columns is required.

---

# Expected Internal Schema

The project internally works with the following normalized columns:

* ticket_id
* subject
* description
* priority
* resolution_time_hours
* customer_tier
* channel
* ticket_type

When using the official Kaggle dataset, columns such as:

* Ticket_ID
* Ticket_Subject
* Ticket_Description
* Priority_Level
* Ticket_Channel
* Resolution_Time_Hours
* Issue_Category

are automatically mapped to the internal schema during preprocessing.

---

# Project Structure

```text
support_integrity_auditor/
│
├── app.py
├── train_pipeline.py
├── predict.py
├── evaluation.py
├── preprocessing.py
├── feature_engineering.py
├── pseudo_labeling.py
├── explainability.py
├── adversarial_testing.py
├── dossier_generator.py
├── visualizations.py
├── model.py
├── utils.py
├── config.py
├── notebook.ipynb
├── requirements.txt
├── README.md
│
├── data/
├── models/
├── outputs/
├── reports/
└── assets/
```

---

# Installation

Clone the repository:

```bash
git clone <repository-url>
cd support_integrity_auditor
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

**macOS/Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the spaCy English language model:

```bash
python -m spacy download en_core_web_sm
```

---

# Training

Run the complete training pipeline:

```bash
python train_pipeline.py --input data/tickets.csv
```

The pipeline performs:

* Data preprocessing
* Feature engineering
* Pseudo-label generation
* Ablation study
* Model training
* Explainability generation
* Evidence dossier creation
* Adversarial testing

---

# Model Artifacts

The trained pipeline saves reusable artifacts inside the `models/` directory.

Typical artifacts include:

* model.pkl
* tfidf_vectorizer.pkl
* label_encoders.pkl
* feature_names.json
* embedding_model_name.txt
* config.json

---

# Generated Outputs

During execution, the project generates processed datasets and supporting artifacts inside the `outputs/` and `reports/` directories.

Examples include:

### Outputs

* Processed tickets
* Pseudo-labeled tickets
* Evidence dossiers
* Adversarial prediction results

### Reports

* Evaluation metrics
* Classification report
* Ablation study
* SHAP feature importance
* Curve data

---

# Running Inference

Predict ticket priority mismatches on a new dataset:

```bash
python predict.py --input data/new_tickets.csv --output outputs/predictions.csv
```

---

# Streamlit Dashboard

Launch the interactive application:

```bash
streamlit run app.py
```

The dashboard includes:

* Dashboard Overview
* Single Ticket Prediction
* Batch Prediction
* Analytics
* Model Performance
* Evidence Dossiers
* Adversarial Testing

---

# Future Improvements

* Incorporate additional operational signals such as service health logs and incident data.
* Extend pseudo-label generation with domain-specific severity calibration strategies.
* Support multilingual customer support tickets.
* Enable real-time ticket monitoring and streaming inference.
* Integrate CI/CD pipelines for automated testing and deployment.
* Add experiment tracking and model versioning.
* Extend explainability with counterfactual explanations.
* Deploy the application using Docker and cloud-native infrastructure.

---

# License

This project is released under the **MIT License**.
