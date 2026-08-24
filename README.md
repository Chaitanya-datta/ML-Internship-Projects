# ML-Internship-Projects

A portfolio of Machine Learning, Deep Learning, and Data Science projects completed during an internship and project-based learning program, covering the full pipeline from data exploration to model deployment.

## About This Repository

This repository showcases a collection of Major and Minor Machine Learning projects built as part of an internship and project-based learning program. Each project follows an end-to-end approach, from data cleaning and exploratory analysis to model building, evaluation, and, where applicable, deployment via interactive web applications.

The goal of this repository is to demonstrate practical, hands-on experience with real datasets, standard ML/DL workflows, and complete deliverables such as trained models, evaluation reports, and deployed applications.

## Major Projects

### 1. Indian Pre-Owned Car Price Prediction

Folder: [`Major Projects/IndianUsedCarPricePredictor`](./Major%20Projects/IndianUsedCarPricePredictor)

**What it does:** Predicts the resale price of pre-owned cars in the Indian market based on vehicle features such as maker, model, age, distance driven, engine specifications, and fuel type.

**Objective:** Build an end-to-end regression pipeline, from data cleaning and feature engineering to model training and deployment, to estimate a fair market price for a used car.

**Technologies used:**
- Python, Pandas, NumPy
- LightGBM (final model)
- Streamlit (deployment)

**Key features:**
- Full EDA and data preprocessing pipeline on the training/test dataset
- Feature engineering and categorical encoding
- Model training and evaluation
- Interactive Streamlit app for price prediction
- PDF project report

**How to access:** See the [project folder](./Major%20Projects/IndianUsedCarPricePredictor) for the notebook, source code, and report.

### 2. Intelligent Profile Matching

Folder: [`Major Projects/IntelligentProfileMatching`](./Major%20Projects/IntelligentProfileMatching)

**What it does:** A hybrid recommendation system that calculates compatibility between user profiles by combining semantic text similarity, MBTI personality compatibility, and location proximity, then personalizes the results using an adaptive feedback-learning layer.

**Objective:** Design a self-learning matching algorithm that produces an explainable 0-100% compatibility score and improves its recommendations for each user based on real Accept/Reject feedback.

**Technologies used:**
- Python, Pandas, NumPy
- scikit-learn (TF-IDF, Cosine Similarity, Logistic Regression)
- Streamlit
- Matplotlib

**Key features:**
- Synthetic dataset generation (120 user profiles, 2,479 feedback interactions)
- TF-IDF and cosine similarity semantic matching engine
- Rule-based, explainable MBTI compatibility scoring
- Deterministic location-based scoring
- Adaptive per-user weight learning via logistic regression on feedback
- Top-5 recommendation engine with human-readable match explanations
- Performance evaluation comparing default vs. personalized models (F1 improved from 0.16 to 0.41 on held-out feedback)
- Interactive Streamlit application with live feedback collection

**How to access:** See the [project folder](./Major%20Projects/IntelligentProfileMatching) for the full source code, datasets, and technical report.

## Minor Projects

| Project | Description |
|---|---|
| [DigitClassifierAndMarksCalculator](./Minor%20Projects/DigitClassifierAndMarksCalculator) | A CNN trained on the MNIST dataset for handwritten digit classification (99.16% test accuracy), paired with a Streamlit-based Student Marks Calculator and Performance Analyzer. |
| [ExploratoryDataAnalysis](./Minor%20Projects/ExploratoryDataAnalysis) | An end-to-end exploratory data analysis project covering data cleaning, outlier detection, bivariate/multivariate analysis, and feature engineering on a real-world dataset. |
| [NYCAirbnbPricePrediction](./Minor%20Projects/NYCAirbnbPricePrediction) | A Linear Regression project predicting New York City Airbnb listing prices, including data cleaning, outlier capping, categorical encoding, and residual analysis. |
| [OpenDatasetAnalysisProject](./Minor%20Projects/OpenDatasetAnalysisProject) | An open-ended data science project on a self-selected Kaggle dataset, covering problem definition, data cleaning, visualization, and model evaluation. |
| [RegressionPredictiveModeling](./Minor%20Projects/RegressionPredictiveModeling) | An end-to-end regression pipeline built on a self-selected Kaggle dataset with a continuous target variable, evaluated using RMSE, MAE, and R-squared. |

## Technologies & Skills

**Languages:** Python

**Libraries & Frameworks:** Pandas, NumPy, scikit-learn, TensorFlow / Keras, LightGBM, Matplotlib

**Deployment:** Streamlit

**Techniques:** Exploratory Data Analysis, Data Cleaning & Preprocessing, Feature Engineering, Regression Modeling, Convolutional Neural Networks (CNN), NLP (TF-IDF & Cosine Similarity), Adaptive/Feedback-Based Learning, Model Evaluation (RMSE, MAE, R-squared, Accuracy, Precision, Recall, F1)

**Tools:** Jupyter Notebook, Git & GitHub

## Certifications

- Unlox Internship / Internship & Project-Based Learning Certificate — [`Certificates/Internship/`](./Certificates/Internship)
- MERN Stack Course Completion Certificate — [`Certificates/Course Completion/`](./Certificates/Course%20Completion)

## Repository Structure

```text
ML-Internship-Projects/
│
├── Major Projects/
│   ├── IndianUsedCarPricePredictor/
│   └── IntelligentProfileMatching/
│
├── Minor Projects/
│   ├── DigitClassifierAndMarksCalculator/
│   ├── ExploratoryDataAnalysis/
│   ├── NYCAirbnbPricePrediction/
│   ├── OpenDatasetAnalysisProject/
│   └── RegressionPredictiveModeling/
│
├── Certificates/
│   ├── Internship/
│   │   └── Unlox Internship Certificate
│   └── Course Completion/
│       └── MERN Stack Course Completion Certificate
│
└── .gitignore
```

## How to Use / Run Projects

Each project folder is self-contained. General steps for projects with a Streamlit application:

```bash
# Navigate to the project folder
cd "Major Projects/IntelligentProfileMatching"   # or any other project folder

# Install dependencies
pip install -r requirements.txt

# Launch the Streamlit app (where applicable)
streamlit run app.py
```

Note: Exact filenames and setup steps may vary slightly per project. Refer to the individual project folder (and its own README/report, if included) for precise instructions.

## Author

**Chaitanya Datta**
B.Tech Computer Science and Engineering
Vellore Institute of Technology

LinkedIn: [untachaitanyadatta](https://www.linkedin.com/in/untachaitanyadatta/)