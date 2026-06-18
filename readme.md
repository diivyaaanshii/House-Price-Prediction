# 🏠 House Price Prediction using Machine Learning

## 📌 Project Overview

This project predicts the selling price of a house using Machine Learning techniques. The model is trained on the **House Prices: Advanced Regression Techniques** dataset and uses various house features such as lot area, overall quality, garage capacity, number of bedrooms, bathrooms, and house age to estimate the house price.

The project demonstrates the complete Machine Learning workflow, including data preprocessing, feature engineering, model training, evaluation, visualization, model saving, and deployment using Streamlit.

---

## 🚀 Features

* Data Cleaning and Preprocessing
* Handling Missing Values
* Feature Engineering
* One-Hot Encoding of Categorical Variables
* Linear Regression Model
* Ridge Regression Model
* Lasso Regression Model
* Model Performance Comparison
* Data Visualization
* Feature Importance Analysis
* Correlation Heatmap
* Streamlit Web Application
* Model Serialization using Joblib

---

## 📂 Project Structure

```
house-price-predictor/
│
├── app.py                     # Streamlit application
├── main.py                    # Machine Learning pipeline
├── train.csv                  # Training dataset
├── test.csv                   # Test dataset
├── house_price_model.pkl      # Saved ML model
├── requirements.txt           # Required Python packages
├── README.md                  # Project documentation
├── house.png                  # House image used in app (optional)
└── .gitignore
```

---

## 📊 Dataset

The project uses the **House Prices: Advanced Regression Techniques** dataset.

Target Variable:

* SalePrice

Example Features:

* Lot Area
* Overall Quality
* Garage Capacity
* Number of Bedrooms
* Number of Bathrooms
* House Age
* Living Area
* Basement Area

---

## 🧹 Data Preprocessing

The following preprocessing steps were performed:

* Removed columns with excessive missing values
* Filled missing numerical values using the median
* Filled missing categorical values using the mode
* Created new features:

  * HouseAge
  * TotalBathrooms
* Converted categorical variables into numerical format using One-Hot Encoding

---

## 🤖 Machine Learning Models

Three regression models were implemented:

### 1. Linear Regression

A baseline regression model used to predict house prices.

### 2. Ridge Regression

Adds L2 regularization to reduce overfitting while keeping all features.

### 3. Lasso Regression

Uses L1 regularization and performs automatic feature selection by shrinking less important feature coefficients to zero.

---

## 📈 Model Evaluation

Evaluation metrics used:

* R² Score
* Mean Absolute Error (MAE)

### Results

| Model             | R² Score |    MAE |
| ----------------- | -------: | -----: |
| Linear Regression |   0.8772 | 20,685 |
| Ridge Regression  |   0.8803 | 19,819 |
| Lasso Regression  |   0.8811 | 18,387 |

Among the implemented models, **Lasso Regression** achieved the best overall performance on the test dataset.

---

## 📉 Visualizations

The project includes several visualizations:

* Actual vs Predicted Prices
* Residual Plot
* Error Distribution
* Model Comparison Bar Chart
* Feature Importance Plot
* Correlation Heatmap
* Actual vs Predicted Line Plot

These visualizations help analyze model performance and understand the relationships between different features.

---

## 🌐 Streamlit Web Application

A simple interactive web application was developed using Streamlit.

Users can:

* Enter house details
* Click **Predict Price**
* Receive an estimated selling price instantly

---

## 💻 Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Joblib
* Streamlit

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/house-price-predictor.git
```

Move into the project directory:

```bash
cd house-price-predictor
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Train the Model

```bash
python main.py
```

### Run the Streamlit App

```bash
streamlit run app.py
```

---

## 📸 Screenshots

You can add screenshots of your Streamlit application here.

Suggested screenshots:

* Home Page
* User Input Form
* Prediction Result
* Visualizations

---

## 📚 Machine Learning Workflow

1. Load Dataset
2. Data Cleaning
3. Missing Value Handling
4. Feature Engineering
5. Feature Encoding
6. Train-Test Split
7. Model Training
8. Model Evaluation
9. Data Visualization
10. Model Saving
11. Streamlit Deployment

---

## 🔮 Future Improvements

* Hyperparameter Tuning
* Random Forest Regression
* XGBoost Regression
* Feature Scaling
* Cross Validation
* Model Deployment on Streamlit Cloud
* Docker Containerization
* Cloud Deployment

---

## 👩‍💻 Author

**Divyanshi Diwan**

Final Year Computer Science Student

Interested in:

* Machine Learning
* Artificial Intelligence
* Data Science
* NLP
* Agentic AI

---

## ⭐ Acknowledgements

* Kaggle House Prices Dataset
* Scikit-learn Documentation
* Streamlit Documentation
* Pandas Documentation
