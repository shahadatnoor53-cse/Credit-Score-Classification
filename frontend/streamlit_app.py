import requests
import pandas as pd
import streamlit as st
import os

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CreditScore Pro",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. API CONFIGURATION
# =====================================================

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

LOGIN_URL = f"{API_BASE_URL}/login"
SIGNUP_URL = f"{API_BASE_URL}/signup"
PROFILE_URL = f"{API_BASE_URL}/users/me"
PREDICT_URL = f"{API_BASE_URL}/predict"
HISTORY_URL = f"{API_BASE_URL}/prediction-history"

# =====================================================
# 3. SESSION STATE
# =====================================================

defaults = {
    "access_token": None,
    "current_user": None,
    "theme": "Light",
    "last_prediction": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def get_auth_headers():

    token = st.session_state.access_token

    if not token:
        return {}

    return {
        "Authorization": f"Bearer {token}"
    }


def get_error_message(response):

    try:
        data = response.json()

        return data.get(
            "detail",
            "Something went wrong."
        )

    except (ValueError, AttributeError):
        return response.text or "Unknown API error."


def api_get(url, timeout=15):

    return requests.get(
        url,
        headers=get_auth_headers(),
        timeout=timeout
    )


def api_post(url, payload, timeout=30):

    return requests.post(
        url,
        json=payload,
        headers=get_auth_headers(),
        timeout=timeout
    )


def logout():

    st.session_state.access_token = None
    st.session_state.current_user = None
    st.session_state.last_prediction = None

    st.rerun()


def handle_unauthorized(response):

    if response.status_code == 401:

        st.error(
            "Session expired. Please login again."
        )

        logout()


# =====================================================
# 5. LOGIN AND SIGNUP
# =====================================================

if not st.session_state.access_token:

    st.title("💳 CreditScore Pro")

    st.subheader(
        "Welcome to Credit Intelligence Platform"
    )

    st.write(
        "Securely analyze and understand credit score classifications."
    )

    login_tab, signup_tab = st.tabs(
        ["Login", "Create Account"]
    )


    # ---------------- LOGIN ----------------

    with login_tab:

        st.subheader("Login to Your Account")

        with st.form("login_form"):

            username = st.text_input("Username")

            password = st.text_input(
                "Password",
                type="password"
            )

            login_button = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if login_button:

            if not username.strip() or not password:

                st.warning(
                    "Please enter username and password."
                )

            else:

                try:

                    response = requests.post(
                        LOGIN_URL,
                        json={
                            "username": username.strip(),
                            "password": password
                        },
                        timeout=15
                    )

                    if response.status_code == 200:

                        token = response.json().get(
                            "access_token"
                        )

                        if not token:

                            st.error(
                                "Access token not found."
                            )

                        else:

                            st.session_state.access_token = token

                            user_response = api_get(
                                PROFILE_URL
                            )

                            if user_response.status_code == 200:

                                st.session_state.current_user = (
                                    user_response.json()
                                )

                                st.success(
                                    "Login successful!"
                                )

                                st.rerun()

                            else:

                                st.session_state.access_token = None

                                st.error(
                                    get_error_message(user_response)
                                )

                    else:

                        st.error(
                            get_error_message(response)
                        )

                except requests.exceptions.RequestException as error:

                    st.error(
                        f"Backend connection error: {error}"
                    )


    # ---------------- SIGNUP ----------------

    with signup_tab:

        st.subheader("Create a New Account")

        with st.form("signup_form"):

            full_name = st.text_input("Full Name")

            email = st.text_input("Email")

            new_username = st.text_input("Username")

            new_password = st.text_input(
                "Password",
                type="password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )

            signup_button = st.form_submit_button(
                "Create Account",
                use_container_width=True
            )

        if signup_button:

            if not all([
                full_name.strip(),
                email.strip(),
                new_username.strip(),
                new_password,
                confirm_password
            ]):

                st.warning(
                    "Please complete all fields."
                )

            elif new_password != confirm_password:

                st.error(
                    "Passwords do not match."
                )

            else:

                try:

                    response = requests.post(
                        SIGNUP_URL,
                        json={
                            "full_name": full_name.strip(),
                            "email": email.strip(),
                            "username": new_username.strip(),
                            "password": new_password
                        },
                        timeout=15
                    )

                    if response.status_code in (200, 201):

                        st.success(
                            "Account created successfully! Please login."
                        )

                    else:

                        st.error(
                            get_error_message(response)
                        )

                except requests.exceptions.RequestException as error:

                    st.error(
                        f"Backend connection error: {error}"
                    )

    st.stop()


# =====================================================
# 6. LOAD CURRENT USER
# =====================================================

if st.session_state.current_user is None:

    try:

        response = api_get(PROFILE_URL)

        if response.status_code == 200:

            st.session_state.current_user = response.json()

        elif response.status_code == 401:

            logout()

        else:

            st.error(
                get_error_message(response)
            )

            st.stop()

    except requests.exceptions.RequestException as error:

        st.error(
            f"Backend connection error: {error}"
        )

        st.stop()


current_user = st.session_state.current_user or {}


# =====================================================
# 7. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("💳 CreditScore Pro")

    st.caption("Credit Intelligence Platform")

    st.divider()

    st.subheader("Account")

    st.write(
        f"Welcome, {current_user.get('full_name', current_user.get('username', 'User'))}"
    )

    st.caption(
        current_user.get("email", "")
    )

    st.divider()

    st.subheader("Appearance")

    theme = st.radio(
        "Select Theme",
        ["Light", "Dark"],
        index=0 if st.session_state.theme == "Light" else 1
    )

    st.session_state.theme = theme

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Credit Prediction",
            "Prediction History",
            "My Profile"
        ]
    )

    st.divider()

    if st.button(
        "Logout",
        use_container_width=True
    ):

        logout()

    st.caption("Version 1.0.0")


# =====================================================
# 8. THEME
# =====================================================

if theme == "Dark":

    bg = "#101827"
    card = "#1B293B"
    text = "#F1F5F9"
    border = "#334155"

else:

    bg = "#F4F7FB"
    card = "#FFFFFF"
    text = "#172B4D"
    border = "#DCE3ED"


st.markdown(
    f"""
    <style>

    .stApp {{
        background-color: {bg};
        color: {text};
    }}

    [data-testid="stSidebar"] {{
        background-color: {card};
    }}

    [data-testid="stMetric"] {{
        background-color: {card};
        padding: 18px;
        border-radius: 12px;
        border: 1px solid {border};
    }}

    h1, h2, h3, p, label {{
        color: {text};
    }}

    div.stButton > button,
    div.stFormSubmitButton > button {{
        border-radius: 8px;
        font-weight: 600;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 9. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("📊 Dashboard")

    st.write(
        "Welcome to your Credit Score Intelligence Platform."
    )

    try:

        response = api_get(HISTORY_URL)

        if response.status_code == 200:

            history = response.json().get(
                "history",
                []
            )

            total = len(history)

            good = sum(
                1 for item in history
                if str(item.get(
                    "predicted_credit_score", ""
                )).lower() == "good"
            )

            standard = sum(
                1 for item in history
                if str(item.get(
                    "predicted_credit_score", ""
                )).lower() == "standard"
            )

            poor = sum(
                1 for item in history
                if str(item.get(
                    "predicted_credit_score", ""
                )).lower() == "poor"
            )

            st.caption(
                "Live overview of your credit predictions"
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Predictions", total)
            col2.metric("Good Scores", good)
            col3.metric("Standard Scores", standard)
            col4.metric("Poor Scores", poor)

            st.divider()

            left, right = st.columns(2)

            with left:

                st.subheader(
                    "Credit Score Distribution"
                )

                chart_data = pd.DataFrame({
                    "Credit Score": [
                        "Good",
                        "Standard",
                        "Poor"
                    ],
                    "Predictions": [
                        good,
                        standard,
                        poor
                    ]
                })

                st.bar_chart(
                    chart_data,
                    x="Credit Score",
                    y="Predictions"
                )

            with right:

                st.subheader("Recent Predictions")

                recent_rows = []

                for item in history[:5]:

                    recent_rows.append({
                        "ID": item.get("id"),
                        "Credit Score": item.get(
                            "predicted_credit_score"
                        ),
                        "Date": item.get("created_at")
                    })

                if recent_rows:

                    st.dataframe(
                        recent_rows,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.info(
                        "No predictions available yet."
                    )

        elif response.status_code == 401:

            handle_unauthorized(response)

        else:

            st.error(
                get_error_message(response)
            )

    except requests.exceptions.RequestException as error:

        st.error(
            f"Backend connection error: {error}"
        )


# =====================================================
# 10. CREDIT PREDICTION
# =====================================================

elif page == "Credit Prediction":

    st.title("💳 Credit Score Prediction")

    st.write(
        "Enter customer financial information below."
    )

    st.info(
        "Please provide accurate financial information."
    )

    with st.form("credit_prediction_form"):

        # PERSONAL INFORMATION

        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:

            month = st.selectbox(
                "Month",
                [
                    "January", "February", "March",
                    "April", "May", "June",
                    "July", "August", "September",
                    "October", "November", "December"
                ]
            )

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=28
            )

            occupation = st.text_input(
                "Occupation",
                value="Engineer"
            )

            loan_type = st.text_input(
                "Type of Loan",
                value="Auto Loan, Credit-Builder Loan"
            )

        with col2:

            annual_income = st.number_input(
                "Annual Income",
                min_value=0.0,
                value=50000.0
            )

            monthly_salary = st.number_input(
                "Monthly Inhand Salary",
                min_value=0.0,
                value=4000.0
            )

        st.divider()

        # CREDIT INFORMATION

        st.subheader("Credit Information")

        col1, col2 = st.columns(2)

        with col1:

            bank_accounts = st.number_input(
                "Number of Bank Accounts",
                min_value=0,
                max_value=100,
                value=3
            )

            credit_cards = st.number_input(
                "Number of Credit Cards",
                min_value=0,
                max_value=100,
                value=4
            )

            interest_rate = st.number_input(
                "Interest Rate",
                min_value=0.0,
                value=10.0
            )

            num_loans = st.number_input(
                "Number of Loans",
                min_value=0,
                max_value=100,
                value=2
            )

            delay_due = st.number_input(
                "Delay from Due Date",
                min_value=0,
                max_value=1000,
                value=5
            )

            delayed_payment = st.number_input(
                "Number of Delayed Payments",
                min_value=0.0,
                value=2.0
            )

        with col2:

            credit_limit = st.number_input(
                "Changed Credit Limit",
                min_value=0.0,
                value=8.5
            )

            inquiries = st.number_input(
                "Number of Credit Inquiries",
                min_value=0.0,
                value=2.0
            )

            credit_mix = st.selectbox(
                "Credit Mix",
                ["Good", "Standard", "Bad"]
            )

            outstanding_debt = st.number_input(
                "Outstanding Debt",
                min_value=0.0,
                value=1000.0
            )

            utilization = st.number_input(
                "Credit Utilization Ratio",
                min_value=0.0,
                value=25.0
            )

            history_age = st.number_input(
                "Credit History Age (Months)",
                min_value=0.0,
                value=180.0
            )

        st.divider()

        # PAYMENT INFORMATION

        st.subheader("Payment Information")

        col1, col2 = st.columns(2)

        with col1:

            min_payment = st.selectbox(
                "Payment of Minimum Amount",
                ["Yes", "No", "NM"]
            )

            total_emi = st.number_input(
                "Total EMI per Month",
                min_value=0.0,
                value=100.0
            )

            invested = st.number_input(
                "Amount Invested Monthly",
                min_value=0.0,
                value=200.0
            )

        with col2:

            payment_behaviour = st.selectbox(
                "Payment Behaviour",
                [
                    "Low_spent_Small_value_payments",
                    "Low_spent_Medium_value_payments",
                    "Low_spent_Large_value_payments",
                    "High_spent_Small_value_payments",
                    "High_spent_Medium_value_payments",
                    "High_spent_Large_value_payments"
                ]
            )

            monthly_balance = st.number_input(
                "Monthly Balance",
                min_value=0.0,
                value=300.0
            )

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Predict Credit Score",
            use_container_width=True
        )


    # SEND PREDICTION REQUEST

    if submitted:

        if not occupation.strip():

            st.warning(
                "Please enter Occupation."
            )

        elif not loan_type.strip():

            st.warning(
                "Please enter Type of Loan."
            )

        else:

            payload = {

                "Month": month,
                "Age": age,
                "Occupation": occupation.strip(),
                "Type_of_Loan": loan_type.strip(),

                "Annual_Income": annual_income,
                "Monthly_Inhand_Salary": monthly_salary,

                "Num_Bank_Accounts": bank_accounts,
                "Num_Credit_Card": credit_cards,
                "Interest_Rate": interest_rate,
                "Num_of_Loan": num_loans,

                "Delay_from_due_date": delay_due,
                "Num_of_Delayed_Payment": delayed_payment,

                "Changed_Credit_Limit": credit_limit,
                "Num_Credit_Inquiries": inquiries,

                "Credit_Mix": credit_mix,
                "Outstanding_Debt": outstanding_debt,
                "Credit_Utilization_Ratio": utilization,

                "Credit_History_Age": history_age,

                "Payment_of_Min_Amount": min_payment,
                "Total_EMI_per_month": total_emi,
                "Amount_invested_monthly": invested,

                "Payment_Behaviour": payment_behaviour,
                "Monthly_Balance": monthly_balance

            }

            try:

                with st.spinner(
                    "Analyzing credit information..."
                ):

                    response = api_post(
                        PREDICT_URL,
                        payload,
                        timeout=30
                    )

                if response.status_code == 200:

                    result = response.json()

                    predicted_score = result.get(
                        "predicted_credit_score"
                    )

                    if predicted_score not in [
                        "Good",
                        "Standard",
                        "Poor"
                    ]:

                        st.error(
                            "Invalid prediction result received."
                        )

                        st.json(result)

                    else:

                        st.session_state.last_prediction = result

                        st.success(
                            "Prediction completed successfully!"
                        )

                        st.divider()

                        st.subheader(
                            "Prediction Result"
                        )

                        if predicted_score == "Good":

                            st.success(
                                "Credit Score: GOOD"
                            )

                        elif predicted_score == "Poor":

                            st.error(
                                "Credit Score: POOR"
                            )

                        else:

                            st.warning(
                                "Credit Score: STANDARD"
                            )

                        st.metric(
                            "Predicted Credit Score",
                            predicted_score
                        )

                        st.write(
                            "History ID:",
                            result.get("history_id", "N/A")
                        )

                        st.caption(
                            "This is an ML-based classification, not an official credit bureau decision."
                        )

                        st.info(
                            "Your prediction has been saved to the database."
                        )

                elif response.status_code == 401:

                    handle_unauthorized(response)

                else:

                    st.error(
                        f"API Error: {response.status_code}"
                    )

                    st.error(
                        get_error_message(response)
                    )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Backend connection error: {error}"
                )


# =====================================================
# 11. PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.title("📜 Prediction History")

    st.write(
        "View your previous credit score predictions."
    )

    if st.button("🔄 Refresh History"):

        st.rerun()

    try:

        response = api_get(HISTORY_URL)

        if response.status_code == 200:

            result = response.json()

            history = result.get("history", [])

            col1, col2 = st.columns(2)

            col1.metric(
                "Total Predictions",
                result.get(
                    "total_predictions",
                    len(history)
                )
            )

            col2.metric(
                "Records Loaded",
                len(history)
            )

            st.divider()

            if history:

                rows = []

                for item in history:

                    rows.append({

                        "History ID": item.get("id"),

                        "Credit Score": item.get(
                            "predicted_credit_score"
                        ),

                        "Date": item.get(
                            "created_at"
                        )

                    })

                st.subheader("All Predictions")

                st.dataframe(
                    rows,
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = pd.DataFrame(
                    rows
                ).to_csv(index=False)

                st.download_button(
                    "⬇️ Download History CSV",
                    data=csv_data,
                    file_name="credit_score_history.csv",
                    mime="text/csv"
                )

            else:

                st.info(
                    "No prediction history found."
                )

        elif response.status_code == 401:

            handle_unauthorized(response)

        else:

            st.error(
                get_error_message(response)
            )

    except requests.exceptions.RequestException as error:

        st.error(
            f"Backend connection error: {error}"
        )


# =====================================================
# 12. MY PROFILE
# =====================================================

elif page == "My Profile":

    st.title("👤 My Profile")

    st.write(
        "View your account information."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Personal Information")

        st.write(
            "**Full Name:**",
            current_user.get("full_name", "N/A")
        )

        st.write(
            "**Username:**",
            current_user.get("username", "N/A")
        )

    with col2:

        st.subheader("Account Information")

        st.write(
            "**Email:**",
            current_user.get("email", "N/A")
        )

        st.write(
            "**User ID:**",
            current_user.get("id", "N/A")
        )

    st.divider()

    st.success(
        "Your account is successfully connected to CreditScore Pro."
    )

    if st.button(
        "Logout from Account",
        use_container_width=True
    ):

        logout()


# =====================================================
# END OF APPLICATION
# =====================================================

