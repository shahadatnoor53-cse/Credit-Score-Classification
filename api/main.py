from api.database import Base, engine
from api import models
from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from fastapi import status
from datetime import timedelta
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jwt.exceptions import InvalidTokenError

from api.database import get_db
from api import models, schemas, crud
from api.prediction import predict_credit_score
from api.auth import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token
)

app = FastAPI(
    title="Credit Score Classification API",
    description="API for Credit Score Prediction",
    version="1.0.0"
)
security = HTTPBearer()
def get_authenticated_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    try:
        payload = decode_access_token(credentials.credentials)
        user_id = int(payload.get("sub"))
    except (InvalidTokenError, TypeError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token"
        )

    user = crud.get_user_by_id(db, user_id)

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="User not found"
        )

    return user
Base.metadata.create_all(bind=engine)

@app.get("/")
def home():
    return {
        "message": "Credit Score Classification API is Running!",
        "status": "Success"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/customers", response_model=schemas.CustomerResponse)
def create_customer(
    customer: schemas.CustomerCreate,
    db: Session = Depends(get_db)
):
    return crud.create_customer(db, customer)


@app.get("/customers", response_model=List[schemas.CustomerResponse])
def read_customers(db: Session = Depends(get_db)):
    return crud.get_customers(db)


@app.get("/customers/{record_id}", response_model=schemas.CustomerResponse)
def read_customer(record_id: int, db: Session = Depends(get_db)):
    customer = crud.get_customer(db, record_id)

    if customer is None:
        raise HTTPException(status_code=404, detail="Customer not found")

    return customer


@app.put("/customers/{record_id}", response_model=schemas.CustomerResponse)
def update_customer(
    record_id: int,
    customer_data: schemas.CustomerCreate,
    db: Session = Depends(get_db)
):
    customer = crud.update_customer(db, record_id, customer_data)

    if customer is None:
        raise HTTPException(status_code=404, detail="Customer not found")

    return customer


@app.delete("/customers/{record_id}")
def remove_customer(record_id: int, db: Session = Depends(get_db)):
    customer = crud.delete_customer(db, record_id)

    if customer is None:
        raise HTTPException(status_code=404, detail="Customer not found")

    return {"message": "Customer deleted successfully"}



@app.get("/prediction-history")
def read_prediction_history(
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_authenticated_user)
):
    history = crud.get_prediction_history(
        db,
        current_user.id
    )

    return {
        "status": "success",
        "total_predictions": len(history),
        "history": [
            {
                "id": item.id,
                "customer_data": item.customer_data,
                "predicted_credit_score": item.predicted_credit_score,
                "created_at": item.created_at
            }
            for item in history
        ]
    }



# Credit Score Prediction API

@app.post("/predict")
def predict_customer_credit_score(
    customer: schemas.CreditScorePrediction,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_authenticated_user)
):
    try:
        customer_data = customer.model_dump()

        prediction = predict_credit_score(customer_data)

        saved_record = crud.create_prediction_history(
    db,
    customer_data,
    prediction,
    current_user.id
)
        

        return {
            "status": "success",
            "predicted_credit_score": prediction,
            "history_id": saved_record.id,
            "message": "Prediction saved to database"
        }

    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


# User Signup API

@app.post(
    "/signup",
    response_model=schemas.UserResponse,
    status_code=201
)
def signup_user(
    user: schemas.UserCreate,
    db: Session = Depends(get_db)
):
    if crud.get_user_by_email(db, user.email):
        raise HTTPException(
            status_code=400,
            detail="Email already registered"
        )

    if crud.get_user_by_username(db, user.username):
        raise HTTPException(
            status_code=400,
            detail="Username already taken"
        )

    return crud.create_user(db, user)


# User Login API

@app.post("/login", response_model=schemas.Token)
def login_user(
    user: schemas.UserLogin,
    db: Session = Depends(get_db)
):
    db_user = crud.get_user_by_username(db, user.username)

    if not db_user or not verify_password(
        user.password,
        db_user.hashed_password
    ):
        raise HTTPException(
            status_code=401,
            detail="Incorrect username or password"
        )

    access_token = create_access_token(db_user.id)

    return {
        "access_token": access_token,
        "token_type": "bearer"
    }


# Get Current Logged-in User

from jwt.exceptions import InvalidTokenError



@app.get("/users/me", response_model=schemas.UserResponse)
def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    try:
        payload = decode_access_token(credentials.credentials)
        user_id = int(payload.get("sub"))

    except (InvalidTokenError, TypeError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token"
        )

    user = crud.get_user_by_id(db, user_id)

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="User not found"
        )

    return user
