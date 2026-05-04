import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv('housing.csv')
print(df.head())
print(df.info())
print(df.describe())
print(df.tail())

# Clean and preprocess
# Fill or drop missing values, then encode the location category

df = df.dropna()
df = pd.get_dummies(df, columns=['ocean_proximity'], drop_first=False)

# Add engineered features known to help California housing models
df['rooms_per_household'] = df['total_rooms'] / df['households']
df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
df['population_per_household'] = df['population'] / df['households']

# Display the correlation matrix for insight
plt.figure(figsize=(12, 10))
corr_matrix = df.corr(numeric_only=True)
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# Separate features and target
X = df.drop('median_house_value', axis=1)
y = df['median_house_value']

# Keep numeric and one-hot encoded location columns
numeric_features = [col for col in X.columns if X[col].dtype in [np.float64, np.int64] and not col.startswith('ocean_proximity_')]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features)
    ],
    remainder='passthrough'
)

# Build the model pipeline with a stronger regressor
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42, n_jobs=-1))
])

# Search for good hyperparameters to improve model performance
param_grid = {
    'regressor__n_estimators': [100, 200],
    'regressor__max_depth': [12, 20, None],
    'regressor__min_samples_split': [2, 5]
}

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='r2', n_jobs=-1)
grid_search.fit(x_train, y_train)

best_model = grid_search.best_estimator_
print('Best hyperparameters:', grid_search.best_params_)

# Evaluate the best model
y_pred = best_model.predict(x_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f'Mean Squared Error: {mse:.2f}')
print(f'R^2 Score: {r2:.4f}')

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.4)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linewidth=2)
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title('Actual vs Predicted Prices')
plt.show()

# Prediction from user input
longitude = float(input('Enter the longitude of the house: '))
latitude = float(input('Enter the latitude of the house: '))
housing_median_age = float(input('Enter the housing median age: '))
total_rooms = float(input('Enter the total number of rooms: '))
total_bedrooms = float(input('Enter the total number of bedrooms: '))
population = float(input('Enter the population of the area: '))
households = float(input('Enter the number of households: '))
median_income = float(input('Enter the median income of the area: '))

ocean_options = {
    1: '<1H OCEAN',
    2: 'INLAND',
    3: 'ISLAND',
    4: 'NEAR BAY',
    5: 'NEAR OCEAN'
}
proximity_choice = int(input('Enter the value for ocean proximity (1=<1H OCEAN, 2=INLAND, 3=ISLAND, 4=NEAR BAY, 5=NEAR OCEAN): '))
if proximity_choice not in ocean_options:
    raise ValueError('Invalid ocean proximity choice.')

new_record = {
    'longitude': longitude,
    'latitude': latitude,
    'housing_median_age': housing_median_age,
    'total_rooms': total_rooms,
    'total_bedrooms': total_bedrooms,
    'population': population,
    'households': households,
    'median_income': median_income,
    'rooms_per_household': total_rooms / households,
    'bedrooms_per_room': total_bedrooms / total_rooms,
    'population_per_household': population / households
}

for col in X.columns:
    if col.startswith('ocean_proximity_'):
        new_record[col] = 1 if col == f'ocean_proximity_{ocean_options[proximity_choice]}' else 0

new_data = pd.DataFrame([new_record])
predicted_price = best_model.predict(new_data)
print(f'The predicted price of the house is: {predicted_price[0]:.2f}')
   