import streamlit as st
import joblib
import pandas as pd

st.title("Ecommerce Customer Churn Prediction")
st.write("This app predicts whether a customer is likely to churn.")

pipeline = joblib.load("models/final_pipeline.pkl")
st.write("Model loaded successfully ✅")

# --- Customer Details ---
st.header("Customer Details")

col1, col2, col3 = st.columns(3)

with col1:
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
    city_tier = st.selectbox("City Tier", options=[1, 2, 3])
    warehouse_to_home = st.number_input("Warehouse to Home (km)", min_value=0, max_value=200, value=15)
    hours_on_app = st.number_input("Hours on App", min_value=0.0, max_value=10.0, value=3.0)

with col2:
    num_devices = st.number_input("Devices Registered", min_value=1, max_value=10, value=3)
    satisfaction = st.selectbox("Satisfaction Score", options=[1, 2, 3, 4, 5])
    num_address = st.number_input("Number of Addresses", min_value=1, max_value=20, value=2)
    complain = st.selectbox("Complained Recently?", options=["No", "Yes"])

with col3:
    order_hike = st.number_input("Order Hike From Last Year (%)", min_value=0, max_value=100, value=15)
    coupon_used = st.number_input("Coupons Used", min_value=0, max_value=20, value=1)
    order_count = st.number_input("Order Count", min_value=0, max_value=50, value=3)
    days_since_order = st.number_input("Days Since Last Order", min_value=0, max_value=100, value=5)

cashback = st.number_input("Cashback Amount", min_value=0.0, max_value=1000.0, value=150.0)

# --- Customer Preferences ---
st.header("Customer Preferences")

login_device = st.selectbox("Preferred Login Device", options=["Computer", "Mobile Phone", "Phone"])
payment_mode = st.selectbox("Preferred Payment Mode", options=["Cash on Delivery", "Credit Card", "Debit Card", "E wallet", "UPI"])
gender = st.selectbox("Gender", options=["Female", "Male"])
order_cat = st.selectbox("Preferred Order Category", options=["Fashion", "Grocery", "Laptop & Accessory", "Mobile", "Mobile Phone", "Others"])
marital_status = st.selectbox("Marital Status", options=["Divorced", "Married", "Single"])

# --- Encode categorical selections ---
login_mobile_phone = 1 if login_device == "Mobile Phone" else 0
login_phone = 1 if login_device == "Phone" else 0

payment_credit = 1 if payment_mode == "Credit Card" else 0
payment_debit = 1 if payment_mode == "Debit Card" else 0
payment_ewallet = 1 if payment_mode == "E wallet" else 0
payment_upi = 1 if payment_mode == "UPI" else 0

gender_male = 1 if gender == "Male" else 0

cat_grocery = 1 if order_cat == "Grocery" else 0
cat_laptop = 1 if order_cat == "Laptop & Accessory" else 0
cat_mobile = 1 if order_cat == "Mobile" else 0
cat_mobile_phone = 1 if order_cat == "Mobile Phone" else 0
cat_others = 1 if order_cat == "Others" else 0

marital_married = 1 if marital_status == "Married" else 0
marital_single = 1 if marital_status == "Single" else 0

complain_value = 1 if complain == "Yes" else 0

# --- Predict ---
if st.button("Predict Churn"):
    input_data = pd.DataFrame([{
        "Tenure": tenure,
        "CityTier": city_tier,
        "WarehouseToHome": warehouse_to_home,
        "HourSpendOnApp": hours_on_app,
        "NumberOfDeviceRegistered": num_devices,
        "SatisfactionScore": satisfaction,
        "NumberOfAddress": num_address,
        "Complain": complain_value,
        "OrderAmountHikeFromlastYear": order_hike,
        "CouponUsed": coupon_used,
        "OrderCount": order_count,
        "DaySinceLastOrder": days_since_order,
        "CashbackAmount": cashback,
        "PreferredLoginDevice_Mobile Phone": login_mobile_phone,
        "PreferredLoginDevice_Phone": login_phone,
        "PreferredPaymentMode_Credit Card": payment_credit,
        "PreferredPaymentMode_Debit Card": payment_debit,
        "PreferredPaymentMode_E wallet": payment_ewallet,
        "PreferredPaymentMode_UPI": payment_upi,
        "Gender_Male": gender_male,
        "PreferedOrderCat_Grocery": cat_grocery,
        "PreferedOrderCat_Laptop & Accessory": cat_laptop,
        "PreferedOrderCat_Mobile": cat_mobile,
        "PreferedOrderCat_Mobile Phone": cat_mobile_phone,
        "PreferedOrderCat_Others": cat_others,
        "MaritalStatus_Married": marital_married,
        "MaritalStatus_Single": marital_single
    }])

    prediction = pipeline.predict(input_data)[0]
    probability = pipeline.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"⚠️ This customer is likely to churn. (Probability: {probability:.1%})")
    else:
        st.success(f"✅ This customer is likely to stay. (Probability of churn: {probability:.1%})")
