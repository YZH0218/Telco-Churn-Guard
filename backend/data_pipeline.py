import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import time
from database import engine, Base
import models

def fetch_and_process_telco_data():
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    print(f"Fetching real Telco data from {url}...")
    start_time = time.time()
    
    try:
        df = pd.read_csv(url)
        print(f"Successfully fetched {len(df)} records in {time.time() - start_time:.2f} seconds.")
    except Exception as e:
        print(f"Error fetching data: {e}. Please check your internet connection.")
        return None
    
    # Cleaning data
    # TotalCharges contains some spaces for new users, replace with 0
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', '0'))
    
    # Add prediction columns
    df['churn_probability'] = 0.0
    df['risk_level'] = '未知'
    df['segment'] = '未分配'
    
    return df

def save_to_db(df):
    print("Creating tables in SQLite...")
    # Drop old tables if they exist to avoid confusion
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    
    print("Saving to database...")
    start_time = time.time()
    df.to_sql('telco_users', con=engine, if_exists='replace', index=False, method='multi', chunksize=1000)
    print(f"Saved to DB in {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    df = fetch_and_process_telco_data()
    if df is not None:
        save_to_db(df)
        print("Data pipeline complete!")
