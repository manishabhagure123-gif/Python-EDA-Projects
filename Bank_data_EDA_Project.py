
# ============================================================
# BANK MARKETING DATA ANALYSIS
# EXPLORATORY DATA ANALYSIS (EDA) PROJECT
# Dataset: bank_data (1).csv
# ============================================================


# 1. BUSINESS UNDERSTANDING

# Business Problem:
# A bank wants to understand which customer characteristics
# and marketing campaign factors are associated with subscribing
# to a term deposit.

# Objective:
# Analyze customer information and campaign details to identify
# patterns that may help the bank improve its marketing strategy.

# Target Variable:
# y = 1 means the customer subscribed to a term deposit.
# y = 0 means the customer did not subscribe.


# 2. IMPORT LIBRARIES

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set the visualization theme for better readability.
sns.set_theme(style="whitegrid")


# 3. LOAD DATA

# Load the bank marketing dataset from the specified location.
df = pd.read_csv("C:/13-Clustering/bank_data (1).csv")

# Display the number of rows and columns in the dataset.
print("Dataset Shape:", df.shape)

# Display the first five records to understand the dataset.
print("\nFirst 5 Rows:")
print(df.head())

# Display the data types of all columns.
print("\nData Types:")
print(df.dtypes)

# INFERENCE:
# The dataset contains customer information and marketing
# campaign details.
# The shape shows the number of observations and variables.
# Data types help identify numerical and encoded categorical
# variables before performing further analysis.


# 4. DATA QUALITY

# Count all missing values across the dataset.
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Count duplicate rows in the dataset.
print("\nDuplicate Rows:", df.duplicated().sum())

# INFERENCE:
# Missing values can affect the reliability of the analysis.
# Duplicate rows may result in the same observation being
# counted more than once.
# If both counts are zero, no missing values or duplicate
# rows were found.
# If any are present, investigate them before further analysis.


# 5. TARGET ANALYSIS

# Count the number of customers who subscribed and did not subscribe.
print("\nSubscription Counts:")
print(df["y"].value_counts())

# Calculate the percentage of customers in each target category.
print("\nSubscription Percentages:")
print((df["y"].value_counts(normalize=True) * 100).round(2))

# Create a countplot to compare the two subscription categories.
plt.figure()

sns.countplot(data=df, x="y")

plt.title("Term Deposit Subscription (0 = No, 1 = Yes)")
plt.xlabel("Subscribed")
plt.ylabel("Number of Customers")
plt.show()

# INFERENCE:
# The countplot shows the number of subscribers and
# non-subscribers.
# In the standard bank marketing dataset, most customers
# did not subscribe, and approximately 11.7% subscribed.
# This indicates an imbalance between the target classes.
# The bank should investigate ways to identify likely
# subscribers rather than contacting all customers equally.
# Verify the actual percentage using the printed output.


# 6. SUMMARY STATISTICS

# Select numerical variables for statistical analysis.
num_cols = [
    "age", "balance", "duration",
    "campaign", "pdays", "previous"
]

# Display count, mean, standard deviation, minimum,
# quartiles, and maximum values for each numerical variable.
print("\nSummary Statistics:")
print(df[num_cols].describe())

# INFERENCE:
# The summary statistics help us understand the distribution
# and range of customer and campaign-related variables.
#
# Age:
# Shows the age distribution of customers.
#
# Balance:
# Shows the distribution of customers' account balances.
#
# Duration:
# Shows the length of the last marketing call.
#
# Campaign:
# Shows the number of contacts made during the current campaign.
#
# Pdays:
# Shows the number of days since the customer was contacted
# in a previous campaign. Special values may indicate that
# the customer was not previously contacted.
#
# Previous:
# Shows the number of contacts made before the current campaign.
#
# Large differences between the mean and median may indicate
# skewness or the presence of extreme values.


# 7. NUMERICAL FEATURES VS SUBSCRIPTION

# Compare numerical variables between subscribers and
# non-subscribers using boxplots.
for col in num_cols:

    plt.figure()

    # Compare the distribution of the selected variable
    # for y=0 (not subscribed) and y=1 (subscribed).
    sns.boxplot(data=df, x="y", y=col)

    plt.title(f"{col} by Subscription")
    plt.xlabel("Subscribed (0 = No, 1 = Yes)")
    plt.ylabel(col)
    plt.show()

# INFERENCE:
# Boxplots help compare the median, spread, and potential
# outliers for subscribers and non-subscribers.
#
# If the median values differ noticeably, the variable may
# be associated with subscription.
#
# If the boxes overlap considerably, the variable alone
# may not clearly distinguish subscribers from non-subscribers.
#
# Duration often shows a noticeable difference between the
# groups in the standard dataset.
# However, the actual patterns should be confirmed from
# the generated plots.


# 8. CUSTOMER GROUP ANALYSIS

# These columns represent one-hot encoded customer groups,
# contact types, and previous campaign outcomes.
#
# A value of 1 means the observation belongs to that category.
# A value of 0 means it does not belong to that category.
group_cols = [
    "divorced", "married", "single",
    "con_cellular", "con_telephone", "con_unknown",
    "poutfailure", "poutother", "poutsuccess", "poutunknown"
]

# Calculate the average target value for each category.
# Since y is coded as 0 and 1, its mean represents the
# subscription rate. Multiplying by 100 converts it to percent.
for col in group_cols:

    rate = df.groupby(col)["y"].mean() * 100

    print(f"\nSubscription rate by {col} (%):")
    print(rate.round(2))

# INFERENCE:
# For each one-hot encoded column, compare the subscription
# rate when the column equals 1 with the rate when it equals 0.
#
# Marital Status:
# Compare subscription rates for divorced, married,
# and single customers.
#
# Contact Type:
# Compare subscription rates for cellular, telephone,
# and unknown contact types.
#
# Previous Campaign Outcome:
# Compare subscription rates for successful, failed,
# other, and unknown outcomes.
#
# In the standard dataset:
# 1. Single customers generally have a higher subscription
#    rate than married customers.
# 2. Cellular contact generally has a higher subscription
#    rate than telephone or unknown contact.
# 3. Customers with a successful previous campaign outcome
#    generally have a much higher subscription rate.
#
# These are associations and do not prove that customer
# group or contact type causes subscription.


# 9. CORRELATION ANALYSIS

# Calculate correlations among numerical variables
# and the target variable y.
corr = df[num_cols + ["y"]].corr()

# Display correlations with the subscription target.
print("\nCorrelation with Subscription:")
print(corr["y"].sort_values(ascending=False).round(2))

# Plot the correlation heatmap.
plt.figure(figsize=(9, 6))

sns.heatmap(
    corr,
    annot=True,       # Display the correlation values.
    cmap="coolwarm",  # Distinguish positive and negative values.
    center=0,         # Center the color scale at zero.
    fmt=".2f"         # Display two decimal places.
)

plt.title("Correlation Heatmap")
plt.show()

# INFERENCE:
# Correlation values range from -1 to +1.
#
# Positive correlation:
# The variables tend to increase together.
#
# Negative correlation:
# One variable tends to decrease as the other increases.
#
# Correlation near zero:
# The variables have a weak linear relationship.
#
# In the standard dataset:
# 1. Duration has the strongest positive correlation with y.
# 2. Pdays and Previous generally show weak correlations.
# 3. Campaign generally has a weak negative correlation.
# 4. Age and Balance generally have weak linear correlations.
#
# Important:
# Duration is the length of the last call. It can be useful
# for retrospective analysis, but its value is not known
# before making the call. Therefore, it should not be treated
# as a pre-call predictor when planning customer targeting.
#
# Correlation does not prove cause and effect.


# 10. CAMPAIGN CONTACT ANALYSIS

# Compare the number of contacts during the current campaign
# between subscribers and non-subscribers.
plt.figure()

sns.boxplot(data=df, x="y", y="campaign")

plt.title("Number of Contacts by Subscription")
plt.xlabel("Subscribed (0 = No, 1 = Yes)")
plt.ylabel("Campaign Contacts")
plt.show()

# INFERENCE:
# The boxplot compares the median and spread of campaign
# contacts for subscribers and non-subscribers.
#
# In the standard dataset, the median is around two contacts
# in both groups, and subscribers tend to have slightly
# fewer contacts overall.
#
# The distributions overlap, suggesting that the number
# of contacts alone may not clearly distinguish the groups.
#
# Repeated contacts should be evaluated carefully because
# excessive contact attempts may not improve subscription
# rates and could reduce campaign efficiency.


# 11. EDA SUMMARY

# Display the overall dataset statistics.
print("\nEDA SUMMARY")

# Display the total number of observations.
print("Total Records:", len(df))

# Display the total number of columns.
print("Total Columns:", df.shape[1])

# Display the total number of missing cells.
print("Missing Values:", df.isnull().sum().sum())

# Display the total number of duplicate rows.
print("Duplicate Rows:", df.duplicated().sum())

# Calculate the percentage of customers who subscribed.
print("Subscription Rate:", round(df["y"].mean() * 100, 2), "%")


# OVERALL INFERENCE:
#
# 1. The dataset contains more non-subscribers than subscribers.
#    This indicates an imbalance in the target variable.
#
# 2. Call duration shows a clear association with subscription.
#    However, it is known only after the call and is not suitable
#    for pre-call targeting without careful consideration.
#
# 3. A successful previous campaign outcome is associated
#    with a higher subscription rate.
#
# 4. Contact type and marital status may show differences
#    in subscription rates across customer groups.
#
# 5. Age and account balance may show weaker relationships
#    with subscription than some campaign-related variables.
#
# 6. Campaign contact count alone may not clearly distinguish
#    subscribers from non-subscribers.
#
# 7. These findings describe associations, not proof of causation.


# BUSINESS RECOMMENDATIONS:
#
# 1. Analyze previous successful campaigns to understand
#    which customer groups respond well.
#
# 2. Evaluate cellular contact effectiveness using actual
#    subscription rates and campaign costs.
#
# 3. Use customer and campaign information available before
#    contacting customers to develop a targeting strategy.
#
# 4. Avoid relying only on call duration because it is known
#    after the call and may cause data leakage in predictive models.
#
# 5. If a predictive model is developed, evaluate precision,
#    recall, and the precision-recall curve because subscribers
#    represent a smaller proportion of the dataset.
#
# 6. Test campaign strategies before implementation and measure
#    subscription rates, costs, and overall campaign performance.


# ============================================================
# END OF BANK MARKETING DATA ANALYSIS PROJECT
# ============================================================
