
from pydantic import BaseModel
from typing import Optional


class CustomerCreate(BaseModel):
    customer_id: str
    age: Optional[float] = None
    annual_income: Optional[float] = None
    monthly_inhand_salary: Optional[float] = None
    num_bank_accounts: Optional[int] = None
    num_credit_card: Optional[int] = None
    interest_rate: Optional[float] = None
    outstanding_debt: Optional[float] = None
    credit_utilization_ratio: Optional[float] = None
    credit_history_age: Optional[float] = None
    credit_score: Optional[str] = None


class CustomerResponse(CustomerCreate):
    id: int

    class Config:
        from_attributes = True



class CreditScorePrediction(BaseModel):
    Month: str
    Age: Optional[float] = None
    Occupation: Optional[str] = None
    Type_of_Loan: Optional[str] = None

    Annual_Income: Optional[float] = None
    Monthly_Inhand_Salary: Optional[float] = None

    Num_Bank_Accounts: Optional[int] = None
    Num_Credit_Card: Optional[int] = None
    Interest_Rate: Optional[float] = None
    Num_of_Loan: Optional[int] = None

    Delay_from_due_date: Optional[int] = None
    Num_of_Delayed_Payment: Optional[float] = None
    Changed_Credit_Limit: Optional[float] = None
    Num_Credit_Inquiries: Optional[float] = None

    Credit_Mix: Optional[str] = None
    Outstanding_Debt: Optional[float] = None
    Credit_Utilization_Ratio: Optional[float] = None
    Credit_History_Age: Optional[float] = None

    Payment_of_Min_Amount: Optional[str] = None
    Total_EMI_per_month: Optional[float] = None
    Amount_invested_monthly: Optional[float] = None
    Payment_Behaviour: Optional[str] = None
    Monthly_Balance: Optional[float] = None
    Type_of_Loan: Optional[str] = None


# User Signup Schema
class UserCreate(BaseModel):
    full_name: str
    email: str
    username: str
    password: str


# User Login Schema
class UserLogin(BaseModel):
    username: str
    password: str


# User Response Schema
class UserResponse(BaseModel):
    id: int
    full_name: str
    email: str
    username: str

    class Config:
        from_attributes = True


# Login Token Schema
class Token(BaseModel):
    access_token: str
    token_type: str
