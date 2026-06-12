import pandas as pd

df = pd.read_csv("loan_data.csv")

print("Dataset Loaded Successfully")
print(df)
print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

df['Gender'] = le.fit_transform(df['Gender'])
df['Married'] = le.fit_transform(df['Married'])
df['Education'] = le.fit_transform(df['Education'])
df['Self_Employed'] = le.fit_transform(df['Self_Employed'])
df['Property_Area'] = le.fit_transform(df['Property_Area'])
df['Loan_Status'] = le.fit_transform(df['Loan_Status'])

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

X = df.drop(['Loan_ID', 'Loan_Status'], axis=1)
y = df['Loan_Status']
print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train, y_train)
print("\nModel Trained Successfully")


from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nPredictions:", y_pred)
print("Actual Values:", y_test.values)
print("Accuracy:", accuracy)


import pickle
pickle.dump(model, open("model.pkl", "wb"))
print("Model Saved Successfully")