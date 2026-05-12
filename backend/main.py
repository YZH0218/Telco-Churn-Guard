from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from database import get_db, engine
import models
import pandas as pd
import scipy.stats as stats
import numpy as np

app = FastAPI(title="Telco Churn Guard API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Welcome to Churn Guard API"}

@app.get("/api/summary")
def get_summary(db: Session = Depends(get_db)):
    try:
        total_users = db.query(models.TelcoUser).count()
        high_risk_count = db.query(models.TelcoUser).filter(models.TelcoUser.risk_level.in_(['极高', '高'])).count()
        actual_churn_count = db.query(models.TelcoUser).filter(models.TelcoUser.Churn == 'Yes').count()
        
        actual_churn_rate = (actual_churn_count / total_users * 100) if total_users > 0 else 0
        
        # Calculate average monthly charge using pandas for simplicity here
        query = "SELECT AVG(MonthlyCharges) FROM telco_users"
        avg_charge = pd.read_sql(query, engine).iloc[0, 0] or 0

        return {
            "total_users": total_users,
            "high_risk_count": high_risk_count,
            "actual_churn_rate": actual_churn_rate,
            "avg_charge": float(avg_charge)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/distribution")
def get_distribution():
    try:
        dist_query = "SELECT risk_level, COUNT(*) as cnt FROM telco_users WHERE risk_level != '未知' GROUP BY risk_level"
        dist_df = pd.read_sql(dist_query, engine)
        
        contract_query = "SELECT Contract, risk_level, COUNT(*) as cnt FROM telco_users GROUP BY Contract, risk_level"
        contract_df = pd.read_sql(contract_query, engine)
        
        return {
            "risk_distribution": dist_df.to_dict(orient="records"),
            "contract_distribution": contract_df.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/high-risk-users")
def get_high_risk_users(limit: int = 100, risk_level: str = "全部"):
    try:
        query = """
        SELECT customerID, tenure, Contract, InternetService, MonthlyCharges, TotalCharges, churn_probability, risk_level
        FROM telco_users
        """
        if risk_level != "全部":
            query += f" WHERE risk_level = '{risk_level}'"
        query += f" ORDER BY churn_probability DESC LIMIT {limit}"
        
        df = pd.read_sql(query, engine)
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/scatter-data")
def get_scatter_data():
    try:
        query = "SELECT customerID, TotalCharges, churn_probability, tenure, MonthlyCharges FROM telco_users"
        df = pd.read_sql(query, engine)
        return df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/simulate-ab-test")
def simulate_ab_test(days: int, split_ratio: int, base_conv: float, expected_uplift: float):
    try:
        np.random.seed(42) # For reproducible "random" demo
        daily_traffic = np.random.normal(loc=1500, scale=200, size=days).astype(int)
        
        control_traffic = (daily_traffic * (split_ratio / 100)).astype(int)
        treatment_traffic = daily_traffic - control_traffic
        
        actual_control_p = base_conv / 100.0
        actual_treat_p = (base_conv + expected_uplift) / 100.0
        
        control_convs = np.random.binomial(n=control_traffic, p=actual_control_p)
        treatment_convs = np.random.binomial(n=treatment_traffic, p=actual_treat_p)
        
        df_sim = pd.DataFrame({
            "Day": list(range(1, days + 1)),
            "Control_Traffic": control_traffic,
            "Treatment_Traffic": treatment_traffic,
            "Control_Conversions": control_convs,
            "Treatment_Conversions": treatment_convs
        })
        
        df_sim["Control_Cum_Traffic"] = df_sim["Control_Traffic"].cumsum()
        df_sim["Treatment_Cum_Traffic"] = df_sim["Treatment_Traffic"].cumsum()
        df_sim["Control_Cum_Convs"] = df_sim["Control_Conversions"].cumsum()
        df_sim["Treatment_Cum_Convs"] = df_sim["Treatment_Conversions"].cumsum()
        
        df_sim["Control_CR"] = df_sim["Control_Cum_Convs"] / df_sim["Control_Cum_Traffic"]
        df_sim["Treatment_CR"] = df_sim["Treatment_Cum_Convs"] / df_sim["Treatment_Cum_Traffic"]
        
        n_c = int(df_sim["Control_Cum_Traffic"].iloc[-1])
        n_t = int(df_sim["Treatment_Cum_Traffic"].iloc[-1])
        c_c = int(df_sim["Control_Cum_Convs"].iloc[-1])
        c_t = int(df_sim["Treatment_Cum_Convs"].iloc[-1])
        
        cr_c = float(c_c / n_c) if n_c > 0 else 0.0
        cr_t = float(c_t / n_t) if n_t > 0 else 0.0
        
        p_pool = (c_c + c_t) / (n_c + n_t)
        se_pool = np.sqrt(p_pool * (1 - p_pool) * (1/n_c + 1/n_t))
        z_score = float((cr_t - cr_c) / se_pool)
        p_value = float(stats.norm.sf(abs(z_score)) * 2)
        
        return {
            "n_c": n_c,
            "n_t": n_t,
            "c_c": c_c,
            "c_t": c_t,
            "cr_c": cr_c,
            "cr_t": cr_t,
            "z_score": z_score,
            "p_value": p_value,
            "simulation_data": df_sim.to_dict(orient="list")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
