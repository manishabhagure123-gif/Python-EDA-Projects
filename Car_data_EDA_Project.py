
# ============================================================
# 6. MTCARS - CAR DATA ANALYSIS
# EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================


# ------------------------------------------------------------
# 1. BUSINESS UNDERSTANDING
# ------------------------------------------------------------

# Business Problem:
# Car buyers want to understand how vehicle characteristics
# are related to fuel efficiency.

# Objective:
# Explore car data and identify patterns between MPG and
# variables such as weight, horsepower, cylinders,
# engine displacement, and transmission.

# Business Use:
# This analysis can help compare vehicle characteristics
# and understand which features are associated with
# better fuel efficiency.


# ------------------------------------------------------------
# 2. IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ------------------------------------------------------------
# 3. LOAD AND INSPECT THE DATA
# ------------------------------------------------------------

# Provide the location of the mtcars CSV file.
file_path = "C:/13-Clustering/mtcars.csv"

# Read the CSV file into a Pandas DataFrame.
df = pd.read_csv(file_path)

# Display the first five rows to understand the dataset.
print("\nFirst 5 Rows:")
print(df.head())

# Display the number of rows and columns.
print("\nDataset Shape:")
print(df.shape)

# Display all column names.
print("\nColumn Names:")
print(df.columns.tolist())

# Display the data type of each column.
print("\nData Types:")
print(df.dtypes)


# Inference:
# The dataset contains information about different cars.
# Each row represents a car, and each column represents
# a characteristic such as MPG, weight, or horsepower.
# Check the column names and data types before analysis.


# ------------------------------------------------------------
# 4. DATA QUALITY CHECK
# ------------------------------------------------------------

# Count missing values in every column.
print("\nMissing Values:")
print(df.isnull().sum())

# Count completely duplicated rows.
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Display descriptive statistics for numerical columns.
print("\nSummary Statistics:")
print(df.describe().round(2))


# Inference:
# Missing values can affect calculations and visualizations.
# Duplicate rows should be reviewed before analysis.
# Summary statistics show the average, spread, minimum,
# and maximum values of the numerical variables.

# Remove exact duplicate rows only if any are present.
duplicate_count = df.duplicated().sum()

if duplicate_count > 0:
    df = df.drop_duplicates().copy()
    print("\nDuplicate rows removed:", duplicate_count)
else:
    print("\nNo duplicate rows found.")

# Check missing values before continuing.
if df.isnull().sum().sum() > 0:
    print("\nWarning: Missing values are present.")
    print(df.isnull().sum())
else:
    print("No missing values found.")


# ------------------------------------------------------------
# 5. VARIABLE DESCRIPTION
# ------------------------------------------------------------

# mpg  = Miles per gallon; higher values indicate better
#        fuel efficiency.
# cyl  = Number of cylinders in the engine.
# disp = Engine displacement.
# hp   = Horsepower.
# drat = Rear axle ratio.
# wt   = Car weight measured in 1,000 pounds.
# qsec = Time taken to complete a quarter-mile.
# vs   = Engine type (0 = V-shaped, 1 = straight).
# am   = Transmission (0 = automatic, 1 = manual).
# gear = Number of forward gears.
# carb = Number of carburetors.

print("\nNumber of Cars:", df.shape[0])
print("Number of Original Variables:", len([
    "mpg", "cyl", "disp", "hp", "drat", "wt",
    "qsec", "vs", "am", "gear", "carb"
]))


# ------------------------------------------------------------
# 6. DISTRIBUTION OF NUMERICAL FEATURES
# ------------------------------------------------------------

# Select numerical features for distribution analysis.
distribution_features = [
    "mpg", "disp", "hp", "drat", "wt", "qsec"
]

# Loop through each selected feature.
for col in distribution_features:

    # Draw a histogram to understand the distribution.
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        data=df,
        x=col,
        bins=10,
        kde=True,
        ax=ax
    )

    ax.set_title("Distribution of " + col)
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")

    fig.subplots_adjust(left=0.15, bottom=0.15, top=0.88)
    plt.show()

    # Draw a boxplot to identify the median, spread,
    # and potential outliers.
    fig, ax = plt.subplots(figsize=(8, 4))

    sns.boxplot(
        data=df,
        x=col,
        ax=ax
    )

    ax.set_title("Boxplot of " + col)
    ax.set_xlabel(col)

    fig.subplots_adjust(left=0.15, bottom=0.15, top=0.88)
    plt.show()

    # Print descriptive measures for each feature.
    print("\nStatistics for", col)
    print("Mean:", round(df[col].mean(), 2))
    print("Median:", round(df[col].median(), 2))
    print("Skewness:", round(df[col].skew(), 2))


# Inference:
# Histograms show the shape and frequency distribution
# of each numerical feature.
#
# Boxplots help identify the median, variation, and
# potential outliers.
#
# A noticeable difference between mean and median may
# indicate a skewed distribution.
#
# In this dataset, weight, horsepower, and displacement
# vary considerably across cars.
#
# Potential outliers should be investigated rather than
# automatically removed because they may represent
# genuine differences between vehicles.


# ------------------------------------------------------------
# 7. MPG BY CATEGORICAL CAR FEATURES
# ------------------------------------------------------------

# Compare fuel efficiency across different car categories.
categorical_features = ["cyl", "am", "gear", "carb", "vs"]

for col in categorical_features:

    # Draw boxplots to compare MPG distributions.
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x=col,
        y="mpg",
        ax=ax
    )

    ax.set_title("Fuel Efficiency (MPG) by " + col)
    ax.set_xlabel(col)
    ax.set_ylabel("Miles per Gallon (MPG)")

    plt.tight_layout()
    plt.show()

    # Print average MPG for every category.
    print("\nAverage MPG by", col)
    print(df.groupby(col, observed=False)["mpg"].mean().round(2))


# Inference:
# Cylinders:
# Cars with 4 cylinders generally have higher MPG than
# cars with 6 or 8 cylinders.
#
# Transmission:
# Compare the MPG distributions for automatic and manual
# cars to understand differences in fuel efficiency.
#
# Gears and carburetors:
# MPG varies across categories, but some categories
# contain only a small number of cars.
#
# Engine type:
# Compare the MPG values for V-shaped and straight engines.
#
# These results describe associations in this dataset.
# Other characteristics may also contribute to the differences.


# ------------------------------------------------------------
# 8. SCATTER PLOTS: FEATURES VS MPG
# ------------------------------------------------------------

# Select numerical features to compare with fuel efficiency.
relationship_features = ["wt", "hp", "disp", "qsec"]

for col in relationship_features:

    # Draw a scatter plot to observe the relationship
    # between the selected feature and MPG.
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x=col,
        y="mpg",
        ax=ax
    )

    ax.set_title("Relationship between " + col + " and MPG")
    ax.set_xlabel(col)
    ax.set_ylabel("Miles per Gallon (MPG)")

    plt.tight_layout()
    plt.show()

    # Calculate the Pearson correlation between the feature
    # and MPG to summarize their linear association.
    correlation_value = df[col].corr(df["mpg"])
    print(
        "Correlation between", col, "and MPG:",
        round(correlation_value, 3)
    )


# Inference:
# Weight (wt):
# A negative relationship is expected. Heavier cars
# generally have lower MPG.
#
# Horsepower (hp):
# Higher horsepower is generally associated with
# lower MPG in this dataset.
#
# Engine displacement (disp):
# Larger engine displacement is generally associated
# with lower MPG.
#
# Quarter-mile time (qsec):
# The relationship is less pronounced than the negative
# relationships involving weight, horsepower, and displacement.
#
# Scatter plots and correlations describe associations,
# not proof of cause and effect.


# ------------------------------------------------------------
# 9. CORRELATION ANALYSIS
# ------------------------------------------------------------

# Calculate correlations between numerical variables.
correlation = df.corr(numeric_only=True)

# Display correlations with MPG, sorted from highest to lowest.
print("\nCorrelation with MPG:")
print(
    correlation["mpg"]
    .sort_values(ascending=False)
    .round(3)
)

# Visualize correlations using a heatmap.
fig, ax = plt.subplots(figsize=(10, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    ax=ax
)

ax.set_title("Correlation Heatmap of Car Features")

plt.tight_layout()
plt.show()


# Inference:
# Correlation values range from -1 to +1.
#
# A value close to +1 indicates a strong positive
# linear relationship.
#
# A value close to -1 indicates a strong negative
# linear relationship.
#
# A value close to 0 indicates a weak linear relationship.
#
# MPG is strongly negatively correlated with weight,
# horsepower, and displacement in the mtcars dataset.
#
# MPG has positive correlations with variables such as
# drat and qsec in this dataset.
#
# Some predictor variables are also correlated with
# one another. This may matter when building a predictive
# model because related features can provide overlapping
# information.
#
# Correlation does not prove causation.


# ------------------------------------------------------------
# 10. AVERAGE MPG BY NUMBER OF CYLINDERS
# ------------------------------------------------------------

# Calculate and display average fuel efficiency
# for each cylinder category.
print("\nAverage MPG by Number of Cylinders:")

cylinder_mpg = df.groupby("cyl")["mpg"].mean().round(2)
print(cylinder_mpg)

# Create a bar chart to compare average MPG.
fig, ax = plt.subplots(figsize=(7, 5))

sns.barplot(
    data=df,
    x="cyl",
    y="mpg",
    estimator=np.mean,
    errorbar=None,
    ax=ax
)

ax.set_title("Average MPG by Number of Cylinders")
ax.set_xlabel("Number of Cylinders")
ax.set_ylabel("Average MPG")

plt.tight_layout()
plt.show()


# Inference:
# Four-cylinder cars generally have the highest average MPG.
# Six-cylinder cars have a lower average MPG than four-cylinder cars.
# Eight-cylinder cars generally have the lowest average MPG.
#
# This suggests that fuel efficiency tends to decrease
# as the number of cylinders increases in this dataset.
#
# However, cylinder count alone does not explain every
# difference in fuel efficiency.


# ------------------------------------------------------------
# 11. AVERAGE MPG BY TRANSMISSION
# ------------------------------------------------------------

# Convert numeric transmission codes into readable labels.
df["transmission"] = df["am"].map({
    0: "Automatic",
    1: "Manual"
})

# Calculate average MPG for each transmission type.
print("\nAverage MPG by Transmission:")

transmission_mpg = (
    df.groupby("transmission", observed=False)["mpg"]
    .mean()
    .round(2)
)

print(transmission_mpg)

# Draw a bar chart to compare average MPG.
fig, ax = plt.subplots(figsize=(7, 5))

sns.barplot(
    data=df,
    x="transmission",
    y="mpg",
    estimator=np.mean,
    errorbar=None,
    ax=ax
)

ax.set_title("Average MPG by Transmission")
ax.set_xlabel("Transmission")
ax.set_ylabel("Average MPG")

plt.tight_layout()
plt.show()


# Inference:
# The chart compares the average fuel efficiency of
# automatic and manual cars.
#
# In the mtcars dataset, manual cars generally have
# higher average MPG than automatic cars.
#
# This suggests an association between transmission
# type and fuel efficiency in this sample.
#
# It does not prove that transmission alone causes
# better fuel efficiency because weight, horsepower,
# and engine size may also differ between groups.


# ------------------------------------------------------------
# 12. MPG BY WEIGHT GROUP
# ------------------------------------------------------------

# Divide the weight values into three groups:
# Light, Medium, and Heavy.
df["weight_group"] = pd.cut(
    df["wt"],
    bins=3,
    labels=["Light", "Medium", "Heavy"],
    include_lowest=True
)

# Calculate average MPG for each weight group.
print("\nAverage MPG by Weight Group:")

weight_group_mpg = (
    df.groupby("weight_group", observed=False)["mpg"]
    .mean()
    .round(2)
)

print(weight_group_mpg)

# Draw boxplots to compare MPG distributions
# across the three weight groups.
fig, ax = plt.subplots(figsize=(7, 5))

sns.boxplot(
    data=df,
    x="weight_group",
    y="mpg",
    order=["Light", "Medium", "Heavy"],
    ax=ax
)

ax.set_title("Fuel Efficiency by Weight Group")
ax.set_xlabel("Weight Group")
ax.set_ylabel("Miles per Gallon (MPG)")

plt.tight_layout()
plt.show()


# Inference:
# Light cars generally have higher MPG.
# Heavy cars generally have lower MPG.
#
# The boxplot compares the median, spread, and potential
# outliers of MPG within each weight group.
#
# If the median MPG decreases from Light to Medium
# to Heavy, it supports a negative relationship between
# weight and fuel efficiency.
#
# The groups may overlap because fuel efficiency also
# depends on other vehicle characteristics.


# ------------------------------------------------------------
# 13. FINAL EDA SUMMARY
# ------------------------------------------------------------

print("\n============== FINAL EDA SUMMARY ==============")

# Display the number of cars and original variables.
print("Number of cars:", df.shape[0])
print("Number of original variables: 11")

# Summarize fuel-efficiency values.
print("\nMPG Summary:")
print("Average MPG:", round(df["mpg"].mean(), 2))
print("Minimum MPG:", round(df["mpg"].min(), 2))
print("Maximum MPG:", round(df["mpg"].max(), 2))

# Display correlations between MPG and selected features.
print("\nCorrelation of MPG with Selected Features:")

print(
    df[["mpg", "wt", "hp", "disp", "qsec"]]
    .corr()["mpg"]
    .round(3)
)

# Display average MPG by cylinder count.
print("\nAverage MPG by Cylinders:")

print(
    df.groupby("cyl")["mpg"]
    .mean()
    .round(2)
)

# Display average MPG by transmission.
print("\nAverage MPG by Transmission:")

print(
    df.groupby("transmission", observed=False)["mpg"]
    .mean()
    .round(2)
)


# ------------------------------------------------------------
# 14. FINAL INFERENCE AND BUSINESS RECOMMENDATION
# ------------------------------------------------------------

print("\n============== FINAL INFERENCE ==============")

print("1. The mtcars dataset contains information about 32 cars.")
print("2. Four-cylinder cars generally have higher average MPG.")
print("3. Manual cars have higher average MPG in this dataset.")
print("4. Weight, horsepower, and displacement have negative")
print("   associations with MPG.")
print("5. Lighter cars generally show better fuel efficiency.")
print("6. These findings describe this dataset and do not")
print("   prove that any single feature causes better MPG.")

print("\nBusiness Recommendation:")
print(
    "When comparing fuel efficiency, examine vehicle weight, "
    "horsepower, engine displacement, cylinder count, and "
    "transmission together. Validate these patterns using "
    "a larger and more representative dataset before making "
    "general conclusions about cars."
)
