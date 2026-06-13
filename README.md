# Optimus Automate Virtual Internship - Production Machine Learning & NLP Portfolio

This repository contains the complete suite of advanced, production-grade Machine Learning and Natural Language Processing (NLP) solutions developed during my **Optimus Automate Virtual Internship Program**. 

Rather than deploying raw data directly into algorithms, every task here is built utilizing professional software engineering paradigms: structured preprocessing pipelines, rigorous outlier filtering, automated mathematical optimization, hyperparameter grid sweeps, and systematic logging visualizers.

---

## 📁 Project Architecture & Files

The repository is modularly structured into dedicated, task-specific environments:

* 🚢 **titanic_pipeline.ipynb** — Task 1: Passenger Survival Stratified Classification Pipeline
* 🏡 **house_price_prediction.ipynb** — Task 2: Anomaly-Resilient Structural Regression Engine
* 📊 **customer_segmentation.ipynb** — Task 3: Mathematically Optimized Behavioral Clustering
* 🛍️ **sentiment_analysis.ipynb** — Task 4: Text-Normalization & Vectorized Sentiment Classifier

---

## 🛠️ Comprehensive Task Walkthroughs

### 🚢 Task 1: Titanic Passenger Survival Classification

* **Objective:** Predict binary survival outcomes (1 or 0) leveraging historical maritime demographic attributes.
* **Production Preprocessing:** Deployed a Scikit-Learn ColumnTransformer to segregate data processing. Numerical streams handle missing values dynamically via median imputation before feature scaling. Categorical streams execute mode imputation followed by high-cardinality OneHotEncoder parsing.
* **Advanced Feature Engineering:** Engineered deterministic signals including total **FamilySize** tracking, **IsAlone** boolean flags, passenger honorific parsing (**Title** extraction), and textual structural deck mapping (**Cabin** slice indexing).
* **Optimization & Modeling:** Executed stratified test-train partitioning to maintain class parity. Leveraged GridSearchCV running a 5-fold cross-validation scheme to compare an optimized **Logistic Regression** model against a **Random Forest Ensemble**.
* **Metrics Tracked:** Accuracy, Precision, Recall, F1-Score, Confusion Matrices, and ROC-AUC curves.

### 🏡 Task 2: Advanced Real Estate Price Regression Diagnostics

* **Objective:** Predict continuous median residential property valuations using regional demographic and geological coordinates.
* **Unsupervised Anomaly Mitigation:** Integrated an unsupervised **Isolation Forest** anomaly detector (with a 2% contamination margin) to automatically isolate and prune statistical leverage points and outliers prior to mapping regression slopes.
* **Feature Selection & Optimization:** Calculated non-linear feature constraints using **Mutual Information Regression (MI Scores)** to systematically filter maximum signal attributes. Features were standardized via an outlier-resilient RobustScaler.
* **Hyperparameter Sweeps:** Optimized a multi-penalty regularized **ElasticNet Regression** matrix (tuning alpha boundaries and L1/L2 distribution ratios) alongside a deep **Random Forest Regressor**.
* **Metrics Tracked:** Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), R-squared Variance Coefficients, and Residual Error Distribution plotting.

### 📊 Task 3: E-Commerce Customer Segmentation (Unsupervised Optimization)

* **Objective:** Segment an arbitrary consumer transaction base into distinct behavioral personas to power algorithmic targeting.
* **Pipeline Resilience:** Generated highly realistic multi-modal RFM (Recency, Frequency, Monetary) data structures. Mitigated heavy right-skewed revenue variables using a stabilizing log conversion before feeding vectors into a StandardScaler.
* **Mathematical Inflexion Validation:** Implemented an automated clustering validator. The optimal cluster ceiling (**K=3**) was mathematically validated by plotting the **Elbow Method (WCSS)** against detailed **Silhouette Profile Analyses**.
* **Discovered Consumer Personas:** 1. **Casual Shoppers** (High Recency, Low Frequency/Monetary footprint)
  2. **Loyal Regulars** (Stable, predictable interaction sequences)
  3. **VIP Elite** (Maximum velocity spenders with rapid engagement cycles)

### 🛍️ Task 4: Retail Product Reviews Sentiment NLP Engine

* **Objective:** Classify unstructured raw text reviews into distinct discrete sentiment spaces: **Positive**, **Neutral**, or **Negative**.
* **Text Normalization Pipe:** Built a custom regex compilation string pipeline to force text lowercasing, strip special character signatures, dissolve alpha-numeric disruptions, and remove excessive whitespaces.
* **Lexicon Transformation:** Tokenized processed review strings and extracted sparse statistical arrays utilizing a **TF-IDF Vectorizer** operating with custom English stop-word filtration bounds.
* **Classifier Contrast:** Constructed and trained a statistical **Multinomial Naive Bayes** classifier, benchmarking its generalization capabilities directly against a maximum-margin **Linear Support Vector Machine (SVM)** architecture.
* **Metrics Tracked:** Multi-class Classification Reports (F1, Precision, Recall) and heatmap-annotated Confusion Matrices.

---

## ⚙️ Core Technical Ecosystem

All computational pipelines were written, optimized, and validated utilizing an isolated **Python 3.14** engine with the following dependency boundaries:

* `numpy` (Tensor and array manipulation)
* `pandas` (Matrix compilation and structured data analysis)
* `scikit-learn` (Pipelines, tuning, estimators, and metrics)
* `matplotlib` & `seaborn` (Statistical diagnostic visualization)
