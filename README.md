# Drug Classification using Machine Learning

This project implements a machine learning pipeline to predict the type of drug prescribed to patients based on medical attributes. The dataset is preprocessed, analyzed, and multiple SVM models are trained and evaluated.

---

## 📌 Project Objective

To build a classification model that predicts the correct drug type using patient data such as:

- Age
- Sex
- Blood Pressure
- Cholesterol
- Na_to_K ratio

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- sklearn
- Support Vector Machine (SVM)

---

## 📊 Exploratory Data Analysis (EDA)

- Checked for missing values
- Checked for duplicate records
- Analyzed class balance of target variable
- Used `pd.crosstab()` to analyze relationship between Na_to_K and Drug
- Applied binning using `pd.cut()` for range-based analysis

---

## ⚙ Data Preprocessing

- Encoded categorical variables using `LabelEncoder`
- Split data into training and testing sets (80-20 split)

---

## 🤖 Models Implemented

Three SVM models were trained:

1. Default SVM
2. Linear Kernel SVM
3. Polynomial Kernel SVM

Each model was evaluated using Accuracy Score.

---

## 📈 Model Evaluation

Accuracy was calculated using:

```python
accuracy_score(y_test, y_pred)

📁 Project Structure
Drug-Classification/
│
├── drug.csv
├── drug_classification.ipynb
├── README.md


