from sqlalchemy import Column, String, Integer, Float, Boolean, Date
from database import Base
import datetime

class TelcoUser(Base):
    __tablename__ = "telco_users"
    customerID = Column(String(50), primary_key=True)
    gender = Column(String(10))
    SeniorCitizen = Column(Integer)
    Partner = Column(String(10))
    Dependents = Column(String(10))
    tenure = Column(Integer)
    PhoneService = Column(String(10))
    MultipleLines = Column(String(50))
    InternetService = Column(String(50))
    OnlineSecurity = Column(String(50))
    OnlineBackup = Column(String(50))
    DeviceProtection = Column(String(50))
    TechSupport = Column(String(50))
    StreamingTV = Column(String(50))
    StreamingMovies = Column(String(50))
    Contract = Column(String(50))
    PaperlessBilling = Column(String(10))
    PaymentMethod = Column(String(50))
    MonthlyCharges = Column(Float)
    TotalCharges = Column(Float)
    Churn = Column(String(10)) # Yes/No
    
    # Model predictions
    churn_probability = Column(Float, default=0.0)
    risk_level = Column(String(20), default='未知')
    segment = Column(String(50), default='未分配')
