import pandas as pd

df = pd.read_csv("data/loan_data.csv")
df.columns = df.columns.str.strip() 
# removes extra spaces in column names
print(df.head())
print(df.shape)
print(df.columns)
print(df.info())

df["education"] = df["education"].map(({"Graduate":1,"Not Graduate" :0 }))
df["self_employed"] = df["self_employed"].map(({"Yes":1,"No" :0 }))
df["loan_status"] = df["loan_status"].map(({"Approved":1,"Rejected" :0 }))

df = df.drop("loan_id",axis=1) 
# axis = 1  means column ..we dropped the loan id column..learn in pandas

print(df.head())
print(df.dtypes)

# TILL NOW 
# cleaned the dataset by removing extra spaces in column names, converted categorical variables into numerical format using mapping, and dropped irrelevant columns like loan_id to prepare the data for machine learning.”