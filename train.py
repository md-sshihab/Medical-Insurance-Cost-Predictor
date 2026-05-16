import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error,root_mean_squared_error


df = pd.read_csv("insurance (1).csv")

print(df)


df.drop_duplicates()

x = df.drop("charges",axis=1)
y = df["charges"]

numerical_features = x.select_dtypes(include=['int64','float64']).columns
categorical_features = x.select_dtypes(include='object').columns

num_transformer = Pipeline([
    ('imputer',SimpleImputer(strategy='median')),
    ('scaler',StandardScaler())
])


cat_tranformer = Pipeline([
    ('impute',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
])


preprocessing = ColumnTransformer(
    transformers=[
        ('num',num_transformer,numerical_features),
        ('cat',cat_tranformer,categorical_features)
    ]
)


x_train,x_test,y_train,y_test = train_test_split(
    x,y,test_size=0.2,random_state=42
)


gb_model = GradientBoostingRegressor(
    n_estimators=50,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)



gb_pipeline = Pipeline(
    [
        ('preprocessor', preprocessing),
        ('model',gb_model)
    ]
)



gb_pipeline.fit(x_train,y_train)


y_pred = gb_pipeline.predict(x_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")


with open("health_insurance_gb_pipeline.pkl", "wb") as f:
    pickle.dump(gb_pipeline, f)

print(" Gradient Boosting pipeline saved as health_insurance_gb_pipeline.pkl")