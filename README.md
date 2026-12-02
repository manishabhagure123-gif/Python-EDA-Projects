# Project Details

## 1. Bank Marketing Data Analysis – Exploratory Data Analysis (EDA)

### Project Overview
This project analyzes bank customer information and marketing campaign data to understand the factors associated with customers subscribing to a term deposit.

The bank wants to improve its marketing strategy by identifying customer groups and campaign-related factors that show higher subscription rates. Exploratory Data Analysis (EDA) is performed to understand customer characteristics, campaign performance, and subscription patterns.

### Business Problem
Banks conduct marketing campaigns to encourage customers to subscribe to term deposits. However, not every customer responds positively to these campaigns.

The objective is to analyze historical customer and campaign information to identify patterns that may help the bank improve customer targeting and campaign effectiveness.

### Project Objectives
- Understand customer characteristics and marketing campaign information.
- Analyze the percentage of customers who subscribed and did not subscribe.
- Compare customer characteristics between subscribers and non-subscribers.
- Identify customer groups with different subscription rates.
- Understand the relationship between campaign variables and term deposit subscriptions.
- Provide data-driven recommendations to improve marketing campaigns.

### Dataset Information
**Dataset:** `bank_data.csv`

The dataset contains customer information, account-related details, and marketing campaign information.

**Important variables analyzed:**

| Variable | Description |
|---|---|
| age | Age of the customer |
| balance | Average yearly account balance |
| duration | Duration of the last marketing call |
| campaign | Number of contacts during the current campaign |
| pdays | Number of days since the customer was last contacted in a previous campaign |
| previous | Number of contacts made before the current campaign |
| y | Target variable: 1 = subscribed, 0 = not subscribed |

The project also analyzes encoded customer and campaign categories, including:
- Marital status: divorced, married, single
- Contact type: cellular, telephone, unknown
- Previous campaign outcome: failure, other, success, unknown

### Analysis Performed
1. **Data Understanding**
   - Dataset dimensions
   - First five records
   - Column data types

2. **Data Quality Analysis**
   - Missing-value checking
   - Duplicate-record checking

3. **Target Variable Analysis**
   - Subscription counts
   - Subscription percentages
   - Countplot of subscribers and non-subscribers

4. **Descriptive Statistics**
   - Mean, standard deviation, minimum, maximum, and quartiles
   - Analysis of age, balance, call duration, and campaign contacts

5. **Numerical Features vs Subscription**
   - Boxplots comparing subscribers and non-subscribers
   - Comparison of customer and campaign characteristics

6. **Customer Group Analysis**
   - Subscription rates by marital status
   - Subscription rates by contact type
   - Subscription rates by previous campaign outcome

7. **Correlation Analysis**
   - Correlation between numerical variables and subscription
   - Correlation heatmap

8. **Campaign Contact Analysis**
   - Comparison of campaign contact frequency between subscribers and non-subscribers

### Key Insights
- The dataset contains more non-subscribers than subscribers, indicating an imbalance in the target variable.
- Call duration shows a noticeable association with subscription.
- Customers with a successful previous campaign outcome generally show higher subscription rates.
- Contact type and marital status may show differences in subscription rates.
- Age and account balance generally show weaker linear relationships with subscription.
- The number of campaign contacts alone may not clearly distinguish subscribers from non-subscribers.

### Business Recommendations
- Study previous successful campaigns to understand customer response patterns.
- Evaluate cellular contact effectiveness using actual subscription rates and campaign costs.
- Use customer information available before contacting customers to improve targeting.
- Avoid relying only on call duration for pre-call targeting because call duration is known after the call.
- If predictive modelling is developed, evaluate precision and recall because the subscriber group is smaller.
- Test campaign strategies and measure subscription rates and campaign costs.

### Technologies Used
Python, Pandas, Matplotlib, Seaborn

---

## 2. Car Data Analysis – MTcars Dataset (EDA)

### Project Overview
This project performs Exploratory Data Analysis on the MTcars dataset to understand the relationship between vehicle characteristics and fuel efficiency.

The main focus is to analyze Miles Per Gallon (MPG) and understand how factors such as vehicle weight, horsepower, engine displacement, number of cylinders, and transmission type are associated with fuel consumption.

### Business Problem
Car buyers and automobile businesses want to understand how different vehicle specifications are related to fuel efficiency.

This analysis explores vehicle characteristics to identify patterns that can help compare cars based on their fuel efficiency and technical specifications.

### Project Objectives
- Understand the structure and characteristics of the car dataset.
- Analyze the distribution of fuel efficiency (MPG).
- Identify relationships between MPG and vehicle specifications.
- Compare fuel efficiency across cylinder categories.
- Compare average MPG between automatic and manual transmission vehicles.
- Study the relationship between vehicle weight and fuel efficiency.
- Identify important correlations among car features.

### Dataset Information
**Dataset:** `mtcars.csv`

The dataset contains automobile specifications and fuel-efficiency information.

Each row represents a car, and each column represents a vehicle characteristic.

**Variables Used:**

| Variable | Description |
|---|---|
| mpg | Miles per gallon; measures fuel efficiency |
| cyl | Number of engine cylinders |
| disp | Engine displacement |
| hp | Horsepower |
| drat | Rear axle ratio |
| wt | Vehicle weight in 1,000 pounds |
| qsec | Quarter-mile time |
| vs | Engine type: 0 = V-shaped, 1 = straight |
| am | Transmission: 0 = automatic, 1 = manual |
| gear | Number of forward gears |
| carb | Number of carburetors |

### Analysis Performed
1. **Data Understanding**
   - Dataset dimensions
   - First five records
   - Column names and data types

2. **Data Quality Analysis**
   - Missing-value checking
   - Duplicate-record checking

3. **Variable Understanding**
   - Understanding automobile specifications
   - Identification of the target analysis variable: MPG

4. **Distribution Analysis**
   - Histograms with KDE curves
   - Boxplots
   - Mean, median, and skewness analysis

5. **MPG by Categorical Features**
   - MPG comparison by cylinders
   - MPG comparison by transmission
   - MPG comparison by gears
   - MPG comparison by carburetors
   - MPG comparison by engine type

6. **Relationship Analysis**
   - Weight vs MPG
   - Horsepower vs MPG
   - Engine displacement vs MPG
   - Quarter-mile time vs MPG

7. **Correlation Analysis**
   - Correlation matrix
   - Correlation with MPG
   - Correlation heatmap

8. **Average MPG Analysis**
   - Average MPG by number of cylinders
   - Average MPG by transmission type

9. **Weight Group Analysis**
   - Classification of cars into weight groups
   - Comparison of MPG across weight groups

### Key Insights
- Vehicle weight has a strong negative relationship with MPG.
- Horsepower generally shows a negative relationship with MPG.
- Engine displacement generally shows a negative relationship with MPG.
- Four-cylinder cars generally have higher average MPG than six-cylinder and eight-cylinder cars.
- Manual cars generally show higher average MPG than automatic cars in this dataset.
- Fuel efficiency varies across different vehicle specifications.
- Some vehicle features are correlated with one another.

### Business Recommendations
- Consider vehicle weight when evaluating fuel efficiency.
- Compare engine specifications before selecting vehicles based on mileage.
- Analyze cylinder and transmission categories to understand fuel-efficiency differences.
- Use multiple vehicle characteristics rather than relying on a single feature.
- Further investigate vehicle design and performance factors before making conclusions.

### Technologies Used
Python, Pandas, NumPy, Matplotlib, Seaborn

---

## 3. Company Sales Data Analysis – Exploratory Data Analysis (EDA)

### Project Overview
This project analyzes company sales data to understand how product pricing, advertising expenditure, competition, store characteristics, and market conditions are related to sales performance.

The analysis focuses on identifying business factors associated with higher or lower sales and generating insights that can support sales planning and marketing decisions.

### Business Problem
A company wants to understand why sales performance differs across stores and which business factors may be associated with sales.

The company needs to examine pricing, advertising, competitor pricing, product shelf location, store population, and market categories to identify useful sales patterns.

### Project Objectives
- Understand the company's sales dataset.
- Analyze the distribution of product sales.
- Study relationships between sales and numerical business variables.
- Compare sales across different shelf locations.
- Understand sales differences between urban and non-urban stores.
- Compare sales between US and non-US stores.
- Identify important correlations with sales.
- Provide recommendations for improving sales performance.

### Dataset Information
**Dataset:** `Company_Data.csv`

The dataset contains company sales information and store-related business characteristics.

**Variables Used:**

| Variable | Description |
|---|---|
| Sales | Sales of the product in thousands of units |
| CompPrice | Competitor's price |
| Income | Community income level |
| Advertising | Advertising expenditure |
| Population | Population of the area |
| Price | Company's product price |
| ShelveLoc | Product shelf location: Bad, Medium, High |
| Age | Age of the local population |
| Education | Education level of the local population |
| Urban | Whether the store is located in an urban area |
| US | Whether the store is located in the US |

### Analysis Performed
1. **Data Understanding**
   - Dataset dimensions
   - First five records
   - Data types

2. **Data Quality Analysis**
   - Missing-value checking
   - Duplicate-record checking

3. **Descriptive Statistics**
   - Mean
   - Standard deviation
   - Minimum and maximum
   - Quartile analysis

4. **Sales Distribution Analysis**
   - Sales histogram with KDE
   - Sales boxplot
   - Identification of sales variation and potential outliers

5. **Numerical Features vs Sales**
   - Sales vs competitor price
   - Sales vs income
   - Sales vs advertising
   - Sales vs population
   - Sales vs product price
   - Sales vs age
   - Sales vs education

6. **Sales by Store Characteristics**
   - Sales comparison by shelf location
   - Sales comparison by urban and non-urban stores
   - Sales comparison by US and non-US stores

7. **Correlation Analysis**
   - Correlation matrix
   - Correlation of numerical features with Sales
   - Correlation heatmap

8. **Shelf Location Analysis**
   - Average sales by shelf location
   - Comparison of Bad, Medium, and High shelf placement

### Key Insights
- Shelf location may have an important association with sales performance.
- Stores with High shelf placement generally show higher average sales than Medium and Bad shelf locations in the standard dataset.
- Product price generally shows a negative correlation with sales.
- Advertising generally shows a positive correlation with sales.
- Age may show a negative relationship with sales.
- Urban status and population may show weaker linear relationships with sales.
- Sales performance can vary across store characteristics.

### Business Recommendations
- Investigate the impact of product shelf placement on sales.
- Review product pricing strategies in relation to competitor prices.
- Evaluate advertising expenditure and its relationship with sales.
- Compare store-level sales performance across market categories.
- Consider multiple business factors when planning sales strategies.
- Evaluate profit margins and advertising costs before implementing business decisions.

### Technologies Used
Python, Pandas, Matplotlib, Seaborn

---

## 4. US Crime Data Analysis – Exploratory Data Analysis (EDA)

### Project Overview
This project performs Exploratory Data Analysis on US crime data to understand differences in reported crime rates and urban population across different US states.

The analysis focuses on Murder, Assault, Rape, and Urban Population. It identifies states with comparatively high recorded crime rates and explores relationships between crime measures and urban population.

### Business Problem
Crime patterns differ across geographical regions. Understanding these differences can help analysts identify variations in reported crime rates and explore relationships between crime measures and population characteristics.

The objective is to analyze state-level crime data and present meaningful statistical and visual insights.

### Project Objectives
- Understand the structure of the US crime dataset.
- Analyze the distribution of crime measures across states.
- Identify the ten states with the highest values for each crime measure.
- Compare Murder, Assault, and Rape rates.
- Examine relationships between crime measures and urban population.
- Identify correlations among crime variables.
- Present data-driven observations and recommendations for further investigation.

### Dataset Information
**Dataset:** `crime_data.csv`

The dataset contains state-wise crime measures and urban population percentages.

Each row represents a US state.

**Variables Used:**

| Variable | Description |
|---|---|
| State | Name of the US state |
| Murder | Reported murder rate per 100,000 people |
| Assault | Reported assault rate per 100,000 people |
| Rape | Reported rape rate per 100,000 people |
| UrbanPop | Percentage of the population living in urban areas |

### Analysis Performed
1. **Data Understanding**
   - Dataset dimensions
   - First five records
   - Data types
   - State identification using the index

2. **Data Quality Analysis**
   - Missing values by column
   - Total missing values
   - Duplicate-record checking
   - Duplicate state-record checking

3. **Descriptive Statistics**
   - Mean
   - Standard deviation
   - Minimum and maximum
   - Quartile analysis
   - Correlation matrix

4. **Distribution Analysis**
   - Histograms with KDE curves
   - Boxplots
   - Identification of variation and potential outliers

5. **Top 10 State Analysis**
   - Top 10 states by Murder rate
   - Top 10 states by Assault rate
   - Top 10 states by Rape rate
   - Horizontal bar charts for state comparisons

6. **Crime vs Urban Population**
   - Murder vs UrbanPop
   - Assault vs UrbanPop
   - Rape vs UrbanPop
   - Scatterplots with regression trend lines
   - Pearson correlation analysis

7. **Correlation Analysis**
   - Correlation matrix
   - Correlation heatmap
   - Identification of positive and negative relationships

8. **Pairplot Analysis**
   - Pairwise relationships among Murder, Assault, UrbanPop, and Rape
   - Overall comparison of distributions and variable relationships

9. **Final EDA Summary**
   - Number of states
   - Number of variables
   - Missing-value summary
   - Average crime measures
   - State with the highest value for each crime measure

### Key Insights
- Crime measures vary considerably across US states.
- Murder and Assault show a strong positive correlation in the standard dataset.
- Assault and Rape also show a positive correlation.
- Urban population has different levels of association with Murder, Assault, and Rape.
- Top-ten charts help identify states with the highest recorded rates for individual crime measures.
- Histograms and boxplots help identify variations and potential outliers.

### Business Recommendations
- Investigate differences in reported crime rates across states.
- Examine states with unusually high or low values in their local context.
- Use correlation analysis to identify crime measures that tend to vary together.
- Do not use urban population alone to explain crime rates.
- Consider additional social, economic, demographic, and reporting factors.
- Validate the data and use additional information before making policy or resource-allocation decisions.

### Technologies Used
Python, Pandas, Matplotlib, Seaborn

