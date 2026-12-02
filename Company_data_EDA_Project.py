
# ============================================================
# COMPANY SALES DATA ANALYSIS
# EXPLORATORY DATA ANALYSIS (EDA) PROJECT
# Dataset: Company_Data.csv
# ============================================================

# 1. BUSINESS UNDERSTANDING

# Business Problem:
# The company wants to understand which store, pricing,
# advertising, and market factors are related to product sales.

# Objective:
# Analyze sales data to identify patterns and relationships
# that can help improve sales and support business decisions.


# 2. IMPORT LIBRARIES

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set a common theme for better visualization readability.
sns.set_theme(style="whitegrid")


# 3. LOAD DATA

# Load the company sales dataset from the specified location.
df = pd.read_csv("C:/13-Clustering/Company_Data (2).csv")

# Display the number of rows and columns in the dataset.
print("Dataset Shape:", df.shape)

# Display the first five records to understand the data.
print("\nFirst 5 Rows:")
print(df.head())

# Display the data type of each column.
# This helps identify numerical and categorical variables.
print("\nData Types:")
print(df.dtypes)

# INFERENCE:
# The dataset contains information about company sales,
# product prices, advertising, shelf location, and markets.
# The shape and data types help us understand the dataset
# before performing further analysis.


# 4. DATA QUALITY CHECK

# Check missing values in each column.
print("\nMissing Values:")
print(df.isnull().sum())

# Check the number of duplicate rows.
print("\nDuplicate Rows:", df.duplicated().sum())

# INFERENCE:
# Missing values may affect analysis if they are present.
# Duplicate records may affect results by counting the same
# observation more than once.
# If both counts are zero, no missing values or duplicate
# rows were found in the dataset.


# 5. SUMMARY STATISTICS

# Select numerical columns for statistical analysis.
num_cols = [
    "Sales", "CompPrice", "Income", "Advertising",
    "Population", "Price", "Age", "Education"
]

# Display count, mean, standard deviation, minimum,
# quartiles, and maximum for each numerical column.
print("\nSummary Statistics:")
print(df[num_cols].describe())

# INFERENCE:
# The summary statistics show the average, range, and spread
# of the numerical variables.
# A large difference between the mean and median (50% value)
# may indicate a skewed distribution.
# Minimum and maximum values can help identify unusual values.


# 6. SALES DISTRIBUTION

# Plot a histogram with a density curve to understand
# how sales values are distributed across stores.
plt.figure()
sns.histplot(df["Sales"], kde=True)
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.show()

# Plot a boxplot to identify the median, spread, and
# potential outliers in sales.
plt.figure()
sns.boxplot(x=df["Sales"])
plt.title("Sales Boxplot")
plt.xlabel("Sales")
plt.show()

# INFERENCE:
# The histogram shows whether most stores have low,
# medium, or high sales and whether sales are skewed.
# The boxplot shows the median and spread of sales.
# Points beyond the whiskers may indicate unusually high
# or low sales and can be investigated further.
# The actual distribution should be confirmed from the plots.


# 7. NUMERICAL FEATURES VS SALES

# Compare each numerical feature with sales using scatterplots.
# Sales itself is excluded because it is the target variable.
for col in num_cols:
    if col != "Sales":

        plt.figure()

        # Each point represents an observation in the dataset.
        sns.scatterplot(data=df, x=col, y="Sales")

        plt.title(f"Sales vs {col}")
        plt.xlabel(col)
        plt.ylabel("Sales")
        plt.show()

# INFERENCE:
# Scatterplots help identify positive, negative, or weak
# relationships between numerical variables and sales.
#
# Positive relationship:
# Sales tend to increase as the feature increases.
#
# Negative relationship:
# Sales tend to decrease as the feature increases.
#
# Weak relationship:
# No clear upward or downward pattern is visible.
#
# The direction and strength must be confirmed from each plot.


# 8. SALES BY STORE CHARACTERISTICS

# Compare sales across shelf location, urban status,
# and US market status using boxplots.
for col in ["ShelveLoc", "Urban", "US"]:

    plt.figure()

    # Compare sales distributions for each category.
    sns.boxplot(data=df, x=col, y="Sales")

    plt.title(f"Sales by {col}")
    plt.xlabel(col)
    plt.ylabel("Sales")
    plt.show()

# INFERENCE:
# The boxplots compare the median, spread, and possible
# outliers in sales across different store categories.
# Differences between groups may indicate that store
# characteristics are associated with sales.
# Overlapping distributions suggest that other factors
# may also influence differences in sales.


# Average sales by shelf location

# Calculate and display average sales for each shelf category.
print("\nAverage Sales by Shelf Location:")
print(
    df.groupby("ShelveLoc")["Sales"]
      .mean()
      .sort_values(ascending=False)
)

# INFERENCE:
# Compare the average sales of High, Medium, and Bad shelf
# locations. Higher average sales for a category suggest
# an association between that shelf location and sales.
# In the standard Company_Data dataset, High shelf location
# generally has the highest average sales, followed by
# Medium and Bad.


# Average sales by urban location

# Compare average sales for urban and non-urban stores.
print("\nAverage Sales by Urban Store:")
print(df.groupby("Urban")["Sales"].mean())

# INFERENCE:
# The output compares average sales between urban and
# non-urban stores.
# A small difference suggests that urban status alone
# may not explain much of the variation in sales.
# Use the actual output to determine which group has
# higher average sales in this dataset.


# Average sales by US location

# Compare average sales for stores inside and outside the US.
print("\nAverage Sales by US Store:")
print(df.groupby("US")["Sales"].mean())

# INFERENCE:
# The output shows whether average sales differ between
# US and non-US stores.
# In the standard Company_Data dataset, US stores tend
# to have somewhat higher average sales, but the results
# should be verified using the displayed values.
# Average sales differences do not establish causation.


# 9. CORRELATION ANALYSIS

# Calculate correlations among numerical variables.
# Correlation values range from -1 to +1.
corr = df[num_cols].corr()

# Display the correlations between each numerical feature
# and Sales, ordered from highest to lowest.
print("\nCorrelation with Sales:")
print(corr["Sales"].sort_values(ascending=False).round(2))

# Plot a heatmap to visualize correlations among variables.
plt.figure(figsize=(9, 6))

sns.heatmap(
    corr,
    annot=True,       # Display correlation values.
    cmap="coolwarm",  # Use colors to distinguish positive
                      # and negative correlations.
    center=0,         # Center the color scale at zero.
    fmt=".2f"         # Display values to two decimal places.
)

plt.title("Correlation Heatmap")
plt.show()

# INFERENCE:
# A positive correlation means that two variables tend
# to increase together.
# A negative correlation means that one tends to decrease
# as the other increases.
# A correlation close to zero indicates a weak linear
# relationship.
#
# In the standard dataset, Price generally has a negative
# correlation with Sales, while Advertising generally has
# a positive correlation with Sales.
# Correlation measures linear association and does not
# prove that one variable causes changes in another.


# 10. SALES COMPARISON BY SHELF LOCATION

# Calculate average sales for each shelf location and
# sort the results from highest to lowest.
shelf_sales = (
    df.groupby("ShelveLoc")["Sales"]
      .mean()
      .sort_values(ascending=False)
)

# Display average sales as a bar chart for easy comparison.
shelf_sales.plot(
    kind="bar",
    title="Average Sales by Shelf Location"
)

plt.xlabel("Shelf Location")
plt.ylabel("Average Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# INFERENCE:
# The bar chart compares average sales across shelf locations.
# In the standard Company_Data dataset, High shelf location
# generally has the highest average sales, Medium is next,
# and Bad is lowest.
# This suggests that better shelf visibility is associated
# with higher sales.
# Other factors may also contribute to this relationship.


# 11. EDA SUMMARY

# Display an overall summary of the dataset and sales.
print("\nEDA SUMMARY")

# Total number of observations in the dataset.
print("Total Records:", len(df))

# Total number of columns in the dataset.
print("Total Columns:", df.shape[1])

# Total number of missing cells in the dataset.
print("Missing Values:", df.isnull().sum().sum())

# Total number of duplicate rows.
print("Duplicate Rows:", df.duplicated().sum())

# Calculate the overall average sales.
print("Average Sales:", round(df["Sales"].mean(), 2))


# OVERALL INFERENCE:
#
# 1. Shelf location may be strongly associated with sales.
#    Stores with better shelf placement generally show
#    higher average sales in the standard dataset.
#
# 2. Higher product prices tend to be associated with
#    lower sales, as indicated by a negative correlation.
#
# 3. Advertising spending tends to be positively associated
#    with sales, although the strength should be checked
#    using the actual correlation and scatterplot.
#
# 4. Age may have a negative relationship with sales.
#    Confirm this using the scatterplot and correlation value.
#
# 5. Urban status and Population may show weaker linear
#    relationships with sales than some other variables.
#    Verify this using the actual results.
#
# 6. Boxplots help identify differences in sales across
#    shelf locations and market categories.
#
# 7. These findings describe patterns and associations.
#    They do not prove cause-and-effect relationships.
#
# BUSINESS RECOMMENDATION:
# The company can investigate improving product shelf
# placement, review pricing strategies, and evaluate
# advertising effectiveness to support better sales decisions.
# Business decisions should also consider costs, profit margins,
# and results from further analysis.


# ============================================================
# END OF COMPANY SALES DATA ANALYSIS PROJECT
# ============================================================
