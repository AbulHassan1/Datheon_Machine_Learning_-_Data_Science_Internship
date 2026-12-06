# Datheon_Machine_Learning_-_Data_Science_Internship
Datheon Python Programming Internship

This repository contains four machine learning and data science projects completed during the Datheon Python Programming Internship. The projects demonstrate practical applications of Python, data preprocessing, feature engineering, machine learning, model evaluation, and natural language processing.

Projects

Task 1: Multi-Class Benchmark Classification Pipeline (Iris / Wine)

Performed multi-class classification using the Iris/Wine dataset.

Applied data preprocessing and feature scaling using StandardScaler.

Trained and compared Logistic Regression and Decision Tree classifiers.

Evaluated models using Accuracy, Precision, Recall, F1-score, and Confusion Matrices.

Visualized feature relationships and decision boundaries.

Technologies: Python, Pandas, NumPy, Scikit-learn, Seaborn, Matplotlib.

Task 2: Real Estate Housing Price Prediction (Ridge & Lasso Regression)

Developed continuous regression models using the California Housing dataset.

Handled missing values and performed feature engineering, including interaction features.

Applied feature scaling and categorical encoding.

Compared OLS, Ridge (L2), and Lasso (L1) regression models.

Used GridSearchCV for hyperparameter tuning.

Evaluated performance using RMSE, MAE, and R².

Performed residual error analysis and correlation visualization.

Technologies: Python, Pandas, NumPy, Scikit-learn, Seaborn, Matplotlib.

Task 3: Predictive Customer Churn Classifier (Random Forest & XGBoost)

Developed a classification model to predict customer churn using telecom subscription records.

Cleaned and preprocessed customer data, including conversion of TotalCharges into numeric values.

Applied categorical encoding and class imbalance handling.

Trained Random Forest and XGBoost classifiers.

Used cross-validation and evaluated performance using ROC-AUC.

Visualized ROC curves and identified the top 10 influential features.

Technologies: Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib.

Task 4: NLP Sentiment Classification on Customer Reviews (TF-IDF)

Developed a Natural Language Processing (NLP) pipeline to classify positive and negative customer reviews.

Cleaned and normalized text by removing HTML tags, punctuation, and stopwords.

Converted text into numerical features using TfidfVectorizer(max_features=5000).

Trained and compared Multinomial Naive Bayes and Logistic Regression classifiers.

Evaluated sentiment classification performance.

Implemented a reusable predict_sentiment() function for custom review predictions.

Technologies: Python, Pandas, Scikit-learn, NLTK, TF-IDF.

Installation

Clone the repository:

git clone https://github.com/YOUR-USERNAME/Datheon_Python_Programming_Internship.git
cd Datheon_Python_Programming_Internship

Install the required dependencies:

pip install -r requirements.txt

Skills Demonstrated

Python Programming

Data Cleaning and Preprocessing

Exploratory Data Analysis (EDA)

Feature Engineering and Feature Scaling

Classification and Regression

Ensemble Learning

Hyperparameter Optimization and Cross-Validation

Handling Imbalanced Datasets

Natural Language Processing (NLP)

Model Evaluation and Visualization

Repository Structure

Datheon_Python_Programming_Internship/
│
├── Task-1_Iris_Classification/
├── Task-2_Housing_Regression/
├── Task-3_Customer_Churn/
├── Task-4_Sentiment_Classification/
│
├── README.md
└── requirements.txt

Note: Individual task folders may contain their respective datasets, Python scripts, visualizations, and documentation.

Author
@abulhassan1

Acknowledgment

Completed as part of the Datheon Python Programming Internship, focusing on practical Python development, machine learning, and data science applications.
