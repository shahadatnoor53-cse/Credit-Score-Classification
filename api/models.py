from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, ForeignKey
from sqlalchemy.sql import func

from api.database import Base


class Customer(Base):
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(String(50), unique=True, index=True)

    age = Column(Float)
    annual_income = Column(Float)
    monthly_inhand_salary = Column(Float)

    num_bank_accounts = Column(Integer)
    num_credit_card = Column(Integer)
    interest_rate = Column(Float)

    outstanding_debt = Column(Float)
    credit_utilization_ratio = Column(Float)
    credit_history_age = Column(Float)

    credit_score = Column(String(30))

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    

class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)

    customer_data = Column(JSON, nullable=False)

    predicted_credit_score = Column(
        String(30),
        nullable=False
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)

    full_name = Column(String(100), nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    username = Column(String(50), unique=True, index=True, nullable=False)

    hashed_password = Column(String(255), nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )
   