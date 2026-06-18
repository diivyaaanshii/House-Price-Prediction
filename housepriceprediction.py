# pip install pandas numpy matplotlib seaborn scikit-learn jupyter
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import joblib



df = pd.read_csv("train.csv")

print(df.shape)
print(df.head())
print(df.info())

missing = df.isnull().sum()
print(missing[missing > 0].sort_values(ascending=False))
df.drop(columns=["PoolQC","MiscFeature","Alley","Fence"], inplace=True)

num_cols = df.select_dtypes(include=["int64","float64"]).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

cat_cols = df.select_dtypes(include=["object","string"]).columns

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
print(df.isnull().sum().sum())


##creating features
df["HouseAge"] = 2026 - df["YearBuilt"]

df["TotalBathrooms"] = (
    df["FullBath"] +
    0.5 * df["HalfBath"]
)
print(df[["HouseAge", "TotalBathrooms"]].head())


#Convert Categorical Columns to Numeric
df = pd.get_dummies(df, drop_first=True)
print(df.shape)

#SEperate Features and Target
#X = df.drop("SalePrice", axis=1)
X = df[[
    "LotArea",
    "OverallQual",
    "GarageCars",
    "BedroomAbvGr",
    "FullBath",
    "HouseAge"
]]
y = df["SalePrice"]

print(X.shape)
print(y.shape)

#Split Data into Train and Test
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)

#Train a Linear Regression Model

model = LinearRegression()

model.fit(X_train, y_train)
print("Model trained successfully")

#Make Prediction 
predictions = model.predict(X_test)

print(predictions[:5])

#Evaluate the Model
print("R2 Score:", r2_score(y_test, predictions))
print("MAE:", mean_absolute_error(y_test, predictions))

#Creating Ridge Regression Model
ridge = Ridge(alpha=1.0)
#alpha controls the regularization strength. Higher values mean more regularization.
ridge.fit(X_train, y_train)
ridge_predictions = ridge.predict(X_test)
print("Ridge R2 Score:", r2_score(y_test, ridge_predictions))
print("Ridge MAE:", mean_absolute_error(y_test, ridge_predictions))

#Creating Lasso Regression Model
lasso = Lasso(alpha=100)
lasso.fit(X_train, y_train)
lasso_predictions = lasso.predict(X_test)
print("Lasso R2:", r2_score(y_test, lasso_predictions))
print("Lasso MAE:", mean_absolute_error(y_test, lasso_predictions))

#Plotting Actual vs Predicted Values Scatter Plot
plt.figure(figsize=(8,6))
plt.scatter(y_test,predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
#plt.title("Actual vs Predicted House Prices")
plt.show()


#Plotting Residuals
residuals = y_test - predictions
plt.figure(figsize=(8,6))
plt.scatter(predictions, residuals)
plt.xlabel("Predicted Price")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.axhline(0,color="Red", linestyle="--")
plt.show()

#Error Distribution Plot
errors = y_test - predictions
plt.figure(figsize=(8,6))
plt.hist(errors, bins=30)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Distribution of Prediction Errors")
plt.show()

#Compare regression, ridges, lasso
##Store R2 Scores
linear_r2 = r2_score(y_test, predictions)
ridge_r2 = r2_score(y_test, ridge_predictions)
lasso_r2 = r2_score(y_test, lasso_predictions)
models = ["Linear","Ridge","Lasso"]
scores = [linear_r2, ridge_r2, lasso_r2]
##Plot them
plt.figure(figsize=(8,6))
plt.bar(models, scores)
plt.xlabel("Regression Models")
plt.ylabel("R² Score")
plt.title("Model Performance Comparison")
plt.show()

#Feature Importance (Lasso)
coef = pd.Series(lasso.coef_, index=X.columns)
coef = coef.sort_values()
coef.tail(10).plot(kind="barh")
plt.title("Top 10 Important Features")
plt.show()

#Correlation Heatmap
plt.figure(figsize=(12,10))
sns.heatmap(
    df.corr(numeric_only=True),
    cmap="coolwarm"
)
plt.show()

#Actual vs Predicted Line Plot
plt.figure(figsize=(12,6))
plt.plot(y_test.values[:50], label="Actual")
plt.plot(predictions[:50], label="Predicted")
plt.legend()
plt.title("Actual vs Predicted Prices")
plt.show()

#Save the model
#joblib.dump(lasso, "house_price_model.pkl")
#print("Model saved successfully!")


# 5 Features for Streamlit App (Training a simpler model for streamlit
simple_features = [
    "LotArea",
    "OverallQual",
    "GarageCars",
    "BedroomAbvGr",
    "FullBath",
    "HouseAge"
]
X_simple = df[simple_features]
y_simple = df["SalePrice"]
X_train_simple, X_test_simple, y_train_simple, y_test_simple = train_test_split(
    X_simple,
    y_simple,
    test_size=0.2,
    random_state=42
)
simple_model = LinearRegression()
simple_model.fit(X_train_simple, y_train_simple)
joblib.dump(simple_model, "house_price_model.pkl")
print("Simple model saved successfully!")
