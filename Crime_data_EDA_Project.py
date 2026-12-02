
# ============================================================
# US CRIME DATA ANALYSIS
# EXPLORATORY DATA ANALYSIS (EDA) PROJECT
# Dataset: crime_data.csv
# ============================================================


# 1. BUSINESS UNDERSTANDING

# Business Problem:
# Analyze differences in crime rates and urban population
# across US states to identify patterns and relationships.

# Objective:
# Understand the distribution of crime measures, identify
# states with high reported crime rates, and examine
# relationships between crime measures and urban population.

# Dataset Features:
# Murder   = Reported murder rate per 100,000 people
# Assault  = Reported assault rate per 100,000 people
# Rape     = Reported rape rate per 100,000 people
# UrbanPop = Percentage of the population living in urban areas

# Note:
# EDA identifies patterns and associations.
# It does not prove cause-and-effect relationships.


# 2. IMPORT LIBRARIES

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Apply a common visual theme to improve graph readability.
sns.set_theme(style="whitegrid")


# 3. LOAD DATA

# Read the crime dataset from the specified file location.
df = pd.read_csv("C:/13-Clustering/crime_data.csv")

# The first column contains state names.
# It may have a default name such as "Unnamed: 0".
# Rename it to State for easier identification.
state_col = df.columns[0]
df = df.rename(columns={state_col: "State"})

# Set State as the index so each record can be identified
# by its corresponding state name.
df = df.set_index("State")

# Select numerical columns for analysis.
num_cols = ["Murder", "Assault", "UrbanPop", "Rape"]

# Display the number of rows and columns.
print("Dataset Shape:", df.shape)

# Display the first five records.
print("\nFirst 5 Rows:")
print(df.head())

# Display the data type of each column.
print("\nData Types:")
print(df.dtypes)

# INFERENCE:
# The dataset contains crime measures and urban population
# percentages for different US states.
# The shape shows the number of states and variables.
# The index helps identify individual states in the results.
# Numerical data types allow statistical analysis and plotting.


# 4. DATA QUALITY

# Check missing values separately for each column.
print("\nMissing Values by Column:")
print(df.isnull().sum())

# Calculate the total number of missing cells.
print("\nTotal Missing Values:", df.isnull().sum().sum())

# Count duplicate rows across the numerical columns.
print("Duplicate Rows:", df.duplicated().sum())

# INFERENCE:
# Missing values may affect statistical calculations and plots.
# Duplicate rows may represent repeated observations.
# If the missing-value count is zero, the selected data
# contains no missing cells.
# If duplicates are found, investigate them before removal,
# because different states can have similar numerical values.


# 5. SUMMARY STATISTICS

# Calculate count, mean, standard deviation, minimum,
# quartiles, and maximum for the numerical variables.
print("\nSummary Statistics:")
print(df[num_cols].describe().round(2))

# Calculate the correlation between all numerical variables.
corr = df[num_cols].corr()

# Display the correlation matrix.
print("\nCorrelation Matrix:")
print(corr.round(2))

# INFERENCE:
# Summary statistics explain the central values and variation
# of crime rates and urban population across states.
#
# Mean:
# Shows the average value across the states.
#
# Standard Deviation:
# Shows how widely the values vary around the mean.
#
# Minimum and Maximum:
# Identify the lowest and highest recorded values.
#
# Correlation:
# Helps identify whether two numerical variables tend
# to increase or decrease together.
#
# The actual values should be checked in the output.


# 6. DISTRIBUTION GRAPHS

# Histograms show the frequency distribution of each variable.
# A KDE curve provides a smoothed view of the distribution.
for col in num_cols:

    plt.figure()

    sns.histplot(data=df, x=col, kde=True)

    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()

    # Display an interpretation guide for each histogram.
    print(f"\nInference - {col} Histogram:")
    print("The histogram shows where values are concentrated.")
    print("A long tail may indicate a skewed distribution.")
    print("The width of the distribution shows variation across states.")
    print("Compare the distribution with those of other variables.")

# INFERENCE:
# Histograms help identify common value ranges and unusual patterns.
# A narrow distribution indicates less variation.
# A wide distribution indicates greater variation.
# A long tail indicates that some states have much higher
# or lower values than most other states.


# Boxplots show the median, spread, and potential outliers.
for col in num_cols:

    plt.figure()

    sns.boxplot(x=df[col])

    plt.title(f"Boxplot of {col}")
    plt.xlabel(col)
    plt.show()

    # Display an interpretation guide for each boxplot.
    print(f"\nInference - {col} Boxplot:")
    print("The box shows the middle 50% of the observations.")
    print("The line inside the box represents the median.")
    print("The whiskers show the range within the boxplot rule.")
    print("Points beyond the whiskers may be unusually high or low.")
    print("Investigate unusual states rather than automatically removing them.")

# INFERENCE:
# Boxplots help compare the spread and identify potential outliers.
# States with unusually high values may need further investigation.
# High crime values should not automatically be treated as errors,
# because they may represent genuine differences between states.


# 7. TOP 10 STATES FOR EACH CRIME MEASURE

# Select crime measures for state-level comparisons.
crime_cols = ["Murder", "Assault", "Rape"]

# Identify and visualize the ten states with the highest
# values for each crime measure.
for col in crime_cols:

    # Sort values from highest to lowest and select the top ten.
    top_states = df[col].sort_values(ascending=False).head(10)

    # Create a horizontal bar chart for easier state-name reading.
    plt.figure(figsize=(10, 5))

    sns.barplot(x=top_states.values, y=top_states.index)

    plt.title(f"Top 10 States by {col}")
    plt.xlabel(col)
    plt.ylabel("State")
    plt.tight_layout()
    plt.show()

    # Display the names and values of the top ten states.
    print(f"\nTop 10 states by {col}:")
    print(top_states.round(2))

    # Display the interpretation.
    print(f"\nInference - Top States by {col}:")
    print(f"The chart identifies the ten states with the highest {col} values.")
    print("These states have relatively high recorded rates in this dataset.")
    print("The ranking is based on reported rates, not total incident counts.")

# INFERENCE:
# The top-ten charts help identify states with comparatively
# high recorded rates for each crime measure.
# Different crime measures may have different leading states.
# These rankings do not explain why the differences exist.


# 8. SCATTERPLOTS: CRIME MEASURES VS URBAN POPULATION

# Compare each crime measure with the percentage of people
# living in urban areas.
for col in crime_cols:

    plt.figure()

    # Plot individual states and a fitted linear trend line.
    sns.regplot(
        data=df,
        x="UrbanPop",
        y=col,
        scatter_kws={"alpha": 0.7}
    )

    plt.title(f"{col} vs Urban Population")
    plt.xlabel("Urban Population (%)")
    plt.ylabel(col)
    plt.show()

    # Calculate the Pearson correlation between urban population
    # and the selected crime measure.
    r = df["UrbanPop"].corr(df[col])

    # Classify the strength of the linear association.
    strength = (
        "strong" if abs(r) >= 0.60 else
        "moderate" if abs(r) >= 0.30 else
        "weak"
    )

    # Identify whether the correlation is positive, negative,
    # or exactly zero.
    direction = (
        "positive" if r > 0 else
        "negative" if r < 0 else
        "no"
    )

    # Display the calculated result.
    print(f"\nInference - {col} vs UrbanPop:")
    print(
        f"The linear association is {strength} and {direction} "
        f"(correlation = {r:.2f})."
    )
    print("The scatterplot shows how states vary around the trend line.")
    print("This association does not establish that urbanization causes crime.")

# INFERENCE:
# A positive correlation indicates that states with higher
# urban population percentages tend to have higher values
# for the selected crime measure.
#
# A negative correlation indicates that higher urban population
# percentages tend to be associated with lower values.
#
# A weak correlation indicates little linear association.
# The strength can differ for Murder, Assault, and Rape.
# Correlation does not prove causation.


# 9. CORRELATION HEATMAP

# Display correlations between all selected numerical variables.
plt.figure(figsize=(8, 6))

sns.heatmap(
    corr,
    annot=True,       # Display correlation values in each cell.
    cmap="coolwarm",  # Use colors to distinguish positive
                      # and negative correlations.
    center=0,         # Center the color scale at zero.
    fmt=".2f"         # Show two decimal places.
)

plt.title("Correlation Heatmap")
plt.show()

# Display the interpretation of the heatmap.
print("\nInference - Correlation Heatmap:")
print("Correlations closer to +1 or -1 indicate stronger linear relationships.")
print("Values near 0 indicate weak linear relationships.")
print("Use the matrix to identify crime measures that vary together.")
print("Correlation does not prove cause and effect.")

# INFERENCE:
# Murder and Assault show a strong positive correlation
# in the standard US crime dataset.
# Assault and Rape also show a positive correlation.
# UrbanPop has different strengths of association with each
# crime measure.
# These relationships describe patterns across states only.


# 10. PAIRPLOT

# Create pairwise plots to compare all numerical variables.
# The diagonal shows individual distributions.
# The other plots show relationships between pairs of variables.
sns.pairplot(df[num_cols], diag_kind="hist")

plt.suptitle(
    "Pairplot of Crime and Urban Population Variables",
    y=1.02
)

plt.show()

# INFERENCE:
# The pairplot provides an overall view of the distributions
# and relationships between the numerical variables.
# Upward patterns indicate positive associations.
# Downward patterns indicate negative associations.
# Clusters or distant points may indicate states with
# different crime profiles.
# Further analysis is needed to understand these patterns.


# 11. FINAL EDA SUMMARY

print("\n================ EDA SUMMARY ================")

# Display the number of states included in the dataset.
print("Number of states:", len(df))

# Display the number of numerical variables analyzed.
print("Number of variables:", len(num_cols))

# Display the total number of missing cells in these variables.
print("Missing values:", df[num_cols].isnull().sum().sum())

# Check whether state names are duplicated in the index.
print("Duplicate state records:", df.index.duplicated().sum())

# Calculate and display the average of each numerical variable.
print("\nAverage values:")
print(df[num_cols].mean().round(2))

# Identify the state with the highest value for each crime measure.
print("\nHighest state for each crime measure:")

for col in crime_cols:

    # Find the state name with the maximum value.
    state = df[col].idxmax()

    # Retrieve the corresponding maximum value.
    value = df[col].max()

    print(f"{col}: {state} ({value})")


# OVERALL INFERENCE:

# 1. Crime measures vary considerably across US states.
#
# 2. Murder and Assault have a strong positive correlation
#    in the standard dataset.
#
# 3. Assault and Rape also show a positive correlation.
#
# 4. Urban population has different levels of association
#    with Murder, Assault, and Rape.
#
# 5. Histograms and boxplots help explain distributions,
#    variation, and potential outliers.
#
# 6. Top-ten charts identify states with the highest recorded
#    rates for each crime measure.
#
# 7. These are descriptive findings and do not prove that
#    urbanization or one crime measure causes another.


# BUSINESS RECOMMENDATIONS:

# 1. Investigate differences in reported crime rates across states.
#
# 2. Examine states with unusually high or low values to understand
#    their local context and data-reporting differences.
#
# 3. Use correlation analysis to identify variables that tend
#    to vary together.
#
# 4. Do not use urban population alone to explain crime rates.
#    Other social, economic, demographic, and reporting factors
#    may also be relevant.
#
# 5. Validate the data and consider additional variables before
#    making policy or resource-allocation decisions.
#
# 6. Treat the findings as exploratory evidence rather than
#    proof of cause and effect.


# ============================================================
# END OF US CRIME DATA ANALYSIS PROJECT
# ============================================================
