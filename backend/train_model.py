import pandas as pd
import numpy as np
from sqlalchemy import text
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import time
from database import engine

def train_and_predict():
    print("Fetching data from SQLite...")
    start_time = time.time()
    
    query = "SELECT * FROM telco_users"
    df = pd.read_sql(query, con=engine)
    print(f"Fetched {len(df)} rows in {time.time() - start_time:.2f}s")
    
    # 真实的 Churn 列为 'Yes' 和 'No'
    df['label'] = (df['Churn'] == 'Yes').astype(int)
    
    # 分类特征和连续特征
    categorical_features = [
        'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
        'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
        'PaperlessBilling', 'PaymentMethod'
    ]
    numeric_features = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
    
    X = df[categorical_features + numeric_features]
    y = df['label']
    
    # 构建预处理管道
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ]
    )
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('lr', LogisticRegression(class_weight='balanced', max_iter=1000))
    ])
    
    print("Training Logistic Regression Model on real Telco Data...")
    pipeline.fit(X, y)
    print("Training completed. Model accuracy:", pipeline.score(X, y))
    
    joblib.dump(pipeline, 'churn_model.pkl')
    print("Model saved to churn_model.pkl")
    
    # 预测全量数据的概率
    print("Predicting for all users...")
    probs = pipeline.predict_proba(X)[:, 1]
    df['churn_probability'] = probs
    
    # 风险分级
    conditions = [
        (df['churn_probability'] >= 0.8),
        (df['churn_probability'] >= 0.6) & (df['churn_probability'] < 0.8),
        (df['churn_probability'] >= 0.3) & (df['churn_probability'] < 0.6),
        (df['churn_probability'] < 0.3)
    ]
    choices = ['极高', '高', '中', '低']
    df['risk_level'] = np.select(conditions, choices, default='未知')
    
    print("Updating telco_users table with predictions...")
    start_time = time.time()
    
    # For SQLite, the easiest way to update predictions is to rewrite the table or use to_sql with replace
    # Since it's only 7000 rows, replacing is very fast
    df.drop(columns=['label'], inplace=True)
    df.to_sql('telco_users', con=engine, if_exists='replace', index=False)
    
    print(f"Database updated in {time.time() - start_time:.2f}s")

if __name__ == "__main__":
    train_and_predict()
