import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("bangladesh_student_performance.csv")
print(df)
if "date" in df.columns:
  df.drop(columns=['date'],inplace=True)
  
x = df.drop('hsc_result',axis=1)
y = df['hsc_result']

numeric_features = x.select_dtypes(include=['int64','float64']).columns
categorical_featues = x.select_dtypes(include='object').columns

num_transformer = Pipeline(
    steps=[
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler',StandardScaler())
    ]
)


cat_tranformer = Pipeline(
    steps=[
        ('imputer',SimpleImputer(strategy='most_frequent')),
        ('encoder',OneHotEncoder(handle_unknown='ignore'))
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        ('num',num_transformer,numeric_features),
        ('cat',cat_tranformer,categorical_featues)
    ]
)


rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    n_jobs=-1,
    random_state=42
)


rf_pipe = Pipeline(steps=[
    ('preprocessor',preprocessor),
    ('model',rf_model)
])


x_train,x_test,y_train,y_test = train_test_split(
    x,y,test_size=0.2,random_state=42
)


rf_pipe.fit(x_train,y_train)

y_pred = rf_pipe.predict(x_test)

rmse=np.sqrt(mean_squared_error(y_test,y_pred))
r2=r2_score(y_test,y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")


with open("student_rf_pipeline.pkl","wb")as f:
    pickle.dump(rf_pipe,f)
    
    
print("RandomForest pipeline has savefd as student_rf_pipeline")