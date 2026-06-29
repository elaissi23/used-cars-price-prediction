Used Cars Price Prediction

A supervised regression project that predicts the resale price of used cars from their characteristics, enabling data-driven and differential pricing. Built on a dataset of ~7,250 listings with 14 features, comparing linear models, regularised regression, and tree-based ensembles.

Problem

The used-car market is large and volatile, with prices driven by many uncertain factors (age, usage, brand, engine power, location). Mispricing leads to lost revenue or unsold inventory. The goal is a model that accurately predicts a car's resale price so platforms and sellers can price competitively and profitably.

Framed as a supervised regression problem: learn the relationship between car attributes and a continuous target (price).

Dataset

7,253 rows × 14 features, including both numerical (year, kilometres driven, mileage, engine, power, seats) and categorical (name, location, fuel type, transmission, owner type) variables. The target is Price (in lakhs).

Key data challenges handled:


New_price was ~85% missing and dropped despite its high correlation with price.
Price (target) had missing values — rows without a target were removed.
S.No. is a non-predictive identifier and was dropped.
Extreme outliers in Kilometers_Driven and Price were filtered.


Workflow

Exploratory analysis. Examined distributions, skew, and outliers; built a correlation heatmap. Found severe multicollinearity between engine, power, and new price (correlations 0.85–0.97), and that power and year are the strongest reliable predictors.

Feature engineering.


Extracted Brand from the car name.
Imputed missing numerical values (median, or mode for seats).
Applied log transformations to right-skewed variables (price, kilometres, engine, power) to linearise relationships and stabilise variance.
One-hot encoded categorical variables.


Modelling. Trained and compared Linear Regression, Ridge, Lasso, Decision Tree, and Random Forest, with hyperparameter tuning via GridSearchCV for the tree models. The target was modelled in log space and predictions were reverted with expm1 before scoring.

Results

ModelTest R²Test RMSELinear Regression0.854.03Ridge0.932.78Lasso0.784.88Decision Tree (tuned)0.873.74Random Forest (tuned)0.923.00

Random Forest is the chosen model — best balance of accuracy (Test R² ≈ 0.92, RMSE ≈ 3 lakh), robustness to non-linear relationships and interactions, and built-in feature importance. The plain Decision Tree overfit badly (train R² = 1.0). Linear Regression underperformed because the underlying relationships are non-linear; Ridge's regularisation notably improved on it by taming the multicollinearity.

Key findings


Power dominates pricing — both raw and log-transformed power are the most important features by a wide margin.
Newer cars command higher prices — year is the second strongest driver.
Kilometres driven matters less than expected — only a weak negative correlation with price.
Brand effect is minor — only a few brands (e.g. Mahindra, Mercedes-Benz) show a visible effect.
Log transformations helped — they linearised skewed features and improved model fit across the board.


Possible improvements


Try gradient boosting (XGBoost, LightGBM), which often beats Random Forest on tabular regression.
Engineer additional features: car age, power-to-weight ratios, interaction terms.
Address multicollinearity more explicitly (e.g. drop redundant engine/power variants).
Periodic retraining to track shifting market conditions.


Tools

Python, pandas, NumPy, scikit-learn (LinearRegression, Ridge, Lasso, DecisionTreeRegressor, RandomForestRegressor, GridSearchCV), matplotlib, seaborn. Developed in Google Colab.

How to run

Open the notebook in Google Colab (an "Open in Colab" badge is included) or run locally with Jupyter. The notebook expects used_cars.csv, uploaded at runtime via the Colab file uploader.


Student project for learning supervised regression and model comparison. Not financial advice.
