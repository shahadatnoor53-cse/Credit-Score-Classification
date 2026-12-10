
from sqlalchemy.orm import Session
from api import models, schemas


# Create Customer
def create_customer(db: Session, customer: schemas.CustomerCreate):
    db_customer = models.Customer(**customer.model_dump())

    db.add(db_customer)
    db.commit()
    db.refresh(db_customer)

    return db_customer


# Get All Customers
def get_customers(db: Session):
    return db.query(models.Customer).all()


# Get Customer By ID
def get_customer(db: Session, customer_id: int):
    return db.query(models.Customer).filter(
        models.Customer.id == customer_id
    ).first()


# Update Customer
def update_customer(
    db: Session,
    customer_id: int,
    customer_data: schemas.CustomerCreate
):
    customer = get_customer(db, customer_id)

    if customer is None:
        return None

    for key, value in customer_data.model_dump().items():
        setattr(customer, key, value)

    db.commit()
    db.refresh(customer)

    return customer


# Delete Customer
def delete_customer(db: Session, customer_id: int):
    customer = get_customer(db, customer_id)

    if customer is None:
        return None

    db.delete(customer)
    db.commit()

    return customer


# Save Prediction History

# Save Prediction History
def create_prediction_history(
    db: Session,
    customer_data: dict,
    prediction: str,
    user_id: int
):
    db_prediction = models.PredictionHistory(
        customer_data=customer_data,
        predicted_credit_score=prediction,
        user_id=user_id
    )

    db.add(db_prediction)
    db.commit()
    db.refresh(db_prediction)

    return db_prediction


# Get Prediction History for Specific User
def get_prediction_history(db: Session, user_id: int):

    return db.query(
        models.PredictionHistory
    ).filter(
        models.PredictionHistory.user_id == user_id
    ).order_by(
        models.PredictionHistory.id.desc()
    ).all()

# User Authentication CRUD Functions

from api.auth import hash_password


def get_user_by_email(db: Session, email: str):
    return db.query(models.User).filter(
        models.User.email == email
    ).first()


def get_user_by_username(db: Session, username: str):
    return db.query(models.User).filter(
        models.User.username == username
    ).first()


def get_user_by_id(db: Session, user_id: int):
    return db.query(models.User).filter(
        models.User.id == user_id
    ).first()


def create_user(db: Session, user: schemas.UserCreate):
    hashed_password = hash_password(user.password)

    db_user = models.User(
        full_name=user.full_name,
        email=user.email,
        username=user.username,
        hashed_password=hashed_password
    )

    db.add(db_user)
    db.commit()
    db.refresh(db_user)

    return db_user