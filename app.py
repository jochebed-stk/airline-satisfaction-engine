
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Airline Satisfaction Engine", page_icon="✈️", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("models/xgboost_best.pkl")

model = load_model()

st.title("✈️ Airline Satisfaction Engine")
st.write("Enter passenger and flight details to predict the likely satisfaction category.")

with st.form("passenger_form"):
    st.subheader("Passenger information")
    c1, c2, c3 = st.columns(3)
    with c1:
        Gender = st.selectbox("Gender", ["Male", "Female"])
        customer_type = st.selectbox("Customer type", ["Loyal Customer", "disloyal Customer"])
    with c2:
        age = st.number_input("Age", min_value=1, max_value=100, value=35)
        type_of_travel = st.selectbox("Type of travel", ["Business travel", "Personal Travel"])
    with c3:
        customer_class = st.selectbox("Travel class", ["Business", "Eco", "Eco Plus"])
        flight_distance = st.number_input("Flight distance", min_value=0, value=1000)

    st.subheader("Airline service ratings (0–5)")
    rating_fields = [
        "inflight_wifi_service", "departure_arrival_time_convenient",
        "ease_of_online_booking", "gate_location", "food_and_drink",
        "online_boarding", "seat_comfort", "inflight_entertainment",
        "onboard_service", "leg_room_service", "baggage_handling",
        "checkin_service", "inflight_service", "cleanliness"
    ]
    rating_labels = {
        "inflight_wifi_service": "Inflight Wi-Fi service",
        "departure_arrival_time_convenient": "Departure/arrival time convenience",
        "ease_of_online_booking": "Ease of online booking",
        "gate_location": "Gate location",
        "food_and_drink": "Food and drink",
        "online_boarding": "Online boarding",
        "seat_comfort": "Seat comfort",
        "inflight_entertainment": "Inflight entertainment",
        "onboard_service": "Onboard service",
        "leg_room_service": "Leg room service",
        "baggage_handling": "Baggage handling",
        "checkin_service": "Check-in service",
        "inflight_service": "Inflight service",
        "cleanliness": "Cleanliness"
    }
    cols = st.columns(2)
    values = {}
    for i, field in enumerate(rating_fields):
        with cols[i % 2]:
            values[field] = st.slider(rating_labels[field], 0, 5, 3)

    st.subheader("Flight delays")
    d1, d2 = st.columns(2)
    with d1:
        departure_delay_in_minutes = st.number_input(
            "Departure delay (minutes)", min_value=0.0, value=0.0, step=1.0
        )
    with d2:
        arrival_delay_in_minutes = st.number_input(
            "Arrival delay (minutes)", min_value=0.0, value=0.0, step=1.0
        )

    submitted = st.form_submit_button("Predict satisfaction")

if submitted:
    passenger = {
        "Gender": Gender,
        "customer_type": customer_type,
        "age": age,
        "type_of_travel": type_of_travel,
        "customer_class": customer_class,
        "flight_distance": flight_distance,
        **values,
        "departure_delay_in_minutes": departure_delay_in_minutes,
        "arrival_delay_in_minutes": arrival_delay_in_minutes
    }

    input_df = pd.DataFrame([passenger])
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]

    st.subheader("Prediction result")
    if prediction == 1:
        st.success("Predicted category: Satisfied")
    else:
        st.warning("Predicted category: Neutral or Dissatisfied")

    st.write(f"Probability of Neutral or Dissatisfied: **{probabilities[0] * 100:.2f}%**")
    st.write(f"Probability of Satisfied: **{probabilities[1] * 100:.2f}%**")
    st.caption("This is a machine-learning prediction based on the training dataset, not a guarantee of an individual passenger's actual opinion.")
