"""
**Project title:**  
Road Traffic Accident Data Analysis using Python
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats

print("Libraries imported successfully!")

"""**Load the Road Traffic Accident Dataset**"""

import pandas as pd

df = pd.read_csv(r"/RTA Dataset -  LMS.csv")
#df = pd.read_csv(r"C:\Users\swapn\Downloads\RTA Dataset -  LMS.csv")
print(df.head())
print(df.shape)

print("Dataset loaded successfully!")

print(df.describe())

"""**Analyze Categorical Variables**"""

print(df.describe(include="object"))

"""**Understand Dataset Structure and Data Types**"""

df.info()

"""**Check missing values**"""

missing = df.isnull().sum()

print(missing[missing > 0].sort_values(ascending=False))

"""**Display the first 5 rows**"""

df.head()

"""**Check Dataset Dimensions**"""

print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

"""**Display All Column Names**"""

print(df.columns.tolist())

"""**Calculate Missing Value Percentage**"""

missing_percentage = (df.isnull().sum() / len(df)) * 100

missing_table = pd.DataFrame({
    "Missing Values": df.isnull().sum(),
    "Percentage": missing_percentage
})

missing_table[missing_table["Missing Values"] > 0].sort_values(
    "Percentage",
    ascending=False
)

"""**Check for Duplicate Records**"""

print("Number of duplicate rows:", df.duplicated().sum())

"""**Exploratory Data Analysis**   
Accident Severity Distribution
"""

df["Accident_severity"].value_counts()

"""**Visualization of Accident Severity**"""

plt.figure(figsize=(8,5))

df["Accident_severity"].value_counts().plot(kind="bar")

plt.title("Distribution of Accident Severity")
plt.xlabel("Accident Severity")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=0)
plt.show()

"""**Accident Severity Percentage Analysis**"""

df["Accident_severity"].value_counts(normalize=True) * 100

"""**Accidents by Day of the Week**"""

day_counts = df["Day_of_week"].value_counts()
print(day_counts)

"""**Visualization of Accidents by Day**"""

plt.figure(figsize=(8,5))

day_counts.plot(kind="bar")

plt.title("Number of Accidents by Day of the Week")
plt.xlabel("Day of the Week")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.show()

"""**Accidents by Driver Age Group**"""

df["Age_band_of_driver"].value_counts()

"""**Visualization of Accidents by Age Group**"""

plt.figure(figsize=(8,5))

df["Age_band_of_driver"].value_counts().plot(kind="bar")

plt.title("Accidents by Driver Age Group")
plt.xlabel("Age Group")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.show()

"""**Accidents by Driver Gender**"""

df["Sex_of_driver"].value_counts()

"""**Visualization of Driver Gender**"""

plt.figure(figsize=(6,5))

df["Sex_of_driver"].value_counts().plot(kind="bar")

plt.title("Accidents by Driver Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Accidents")
plt.show()

""" **Accidents by Driving Experience**"""

df["Driving_experience"].value_counts()

"""**Visualization of Driving Experience**"""

plt.figure(figsize=(8,5))

df["Driving_experience"].value_counts().plot(kind="bar")

plt.title("Accidents by Driving Experience")
plt.xlabel("Driving Experience")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.show()

"""**Analysis of Accident Causes**"""

df["Cause_of_accident"].value_counts()

"""**Top 10 Causes of Road Accidents**"""

top_causes = df["Cause_of_accident"].value_counts().head(10)

top_causes

"""**Visualization of Top Accident Causes**"""

plt.figure(figsize=(10,6))

top_causes.sort_values().plot(kind="barh")

plt.title("Top 10 Causes of Road Accidents")
plt.xlabel("Number of Accidents")
plt.ylabel("Cause of Accident")
plt.show()

"""**Analysis of Weather Conditions**"""

df["Weather_conditions"].value_counts()

"""**Visualization of Weather Conditions**"""

plt.figure(figsize=(7,5))

df["Weather_conditions"].value_counts().plot(kind="bar")

plt.title("Accidents by Weather Conditions")
plt.xlabel("Weather Condition")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.show()

"""**Analysis of Road Surface Conditions**"""

df["Road_surface_conditions"].value_counts()

"""**Time Analysis**  
Convert Accident Time into Time Format
"""

df["Time"] = pd.to_datetime(
    df["Time"],
    format="%H:%M:%S",
    errors="coerce"
)

"""**Extract Accident Hour**"""

df["Hour"] = df["Time"].dt.hour

df[["Time", "Hour"]].head()

"""**Accidents by Hour of the Day**"""

hour_counts = df["Hour"].value_counts().sort_index()

hour_counts

"""**Visualization of Accidents by Hour**"""

plt.figure(figsize=(12,5))

hour_counts.plot(kind="line", marker="o")

plt.title("Accidents by Hour of the Day")
plt.xlabel("Hour")
plt.ylabel("Number of Accidents")
plt.xticks(range(24))
plt.grid()
plt.show()

"""**Statistical Analysis**   
Descriptive Statistics of Vehicles and Casualties

"""

numeric_cols = [
    "Number_of_vehicles_involved",
    "Number_of_casualties"
]

df[numeric_cols].describe()

"""**Calculate Mean**"""

df[numeric_cols].mean()

"""**Calculate Median of Vehicles and Casualties**"""

df[numeric_cols].median()

"""**Calculate Mode of Vehicles and Casualties**"""

df[numeric_cols].mode().iloc[0]

"""**Calculate Standard Deviation**"""

df[numeric_cols].std()

"""**Calculate Variance**"""

df[numeric_cols].var()

"""**Calculate Range**"""

for col in numeric_cols:
    print(col, "Range =", df[col].max() - df[col].min())

"""**Calculate Quartiles and Interquartile Range**"""

Q1 = df["Number_of_casualties"].quantile(0.25)
Q3 = df["Number_of_casualties"].quantile(0.75)

IQR = Q3 - Q1

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

"""**Outlier Detection Using IQR Method**"""

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["Number_of_casualties"] < lower_limit) |
    (df["Number_of_casualties"] > upper_limit)
]

print("Number of outliers:", len(outliers))

"""**Boxplot of Number of Casualties**"""

plt.figure(figsize=(7,5))

plt.boxplot(df["Number_of_casualties"].dropna())

plt.title("Boxplot of Number of Casualties")
plt.ylabel("Number of Casualties")
plt.show()

"""**Correlation Analysis**  
Correlation Between Vehicles and Casualties
"""

correlation = df[
    ["Number_of_vehicles_involved",
     "Number_of_casualties"]
].corr()

correlation

"""**Correlation Heatmap**"""

plt.figure(figsize=(6,5))

sns.heatmap(
    correlation,
    annot=True
)

plt.title("Correlation Between Vehicles and Casualties")
plt.show()