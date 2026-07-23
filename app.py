import streamlit as st
import pandas as pd
import joblib

# -------------------- Load Files --------------------
model = joblib.load("./models/LR_Laptop.pkl")
scaler = joblib.load("./models/scaler.pkl")
columns = joblib.load("./models/columns.pkl")

# -------------------- Title --------------------
st.title("💻 Laptop Price Prediction")
st.write("Enter Laptop Details")

# -------------------- Inputs --------------------

rating = st.number_input(
    "Rating",
    min_value=0.0,
    max_value=5.0,
    value=4.2,
    step=0.1
)

no_of_ratings = st.number_input(
    "Number of Ratings",
    min_value=0,
    value=100
)

review = st.number_input(
    "Reviews",
    min_value=0,
    value=50
)

size = st.number_input(
    "Screen Size",
    min_value=10.0,
    value=15.6,
    step=0.1
)

ram = st.number_input(
    "RAM (GB)",
    min_value=2,
    value=8
)

mrp = st.number_input(
    "MRP",
    min_value=1000,
    value=50000
)

company = st.selectbox(
    "Company",
    [
        "APPLE","ASUS","DELL","HP","Lenovo",
        "acer","MSI","ALIENWARE","LG",
        "Mi","realme","SAMSUNG"
    ]
)

processor = st.text_input(
    "Processor",
    value="Intel Core i5 Processor (12th Gen)"
)

memory = st.text_input(
    "Memory",
    value="512 GB SSD"
)

opsys = st.text_input(
    "Operating System",
    value="Windows 11"
)

# -------------------- Prediction --------------------

if st.button("Predict Price"):

    # Create dataframe with all columns
    input_df = pd.DataFrame(0, index=[0], columns=columns)

    # Numeric values
    input_df["Rating"] = rating
    input_df["No_of_ratings"] = no_of_ratings
    input_df["Review"] = review
    input_df["Size"] = size
    input_df["RAM"] = ram
    input_df["MRP"] = mrp

    # One Hot Encoding
    company_col = "Company_" + company
    processor_col = "Processor_" + processor
    memory_col = "Memory_" + memory
    opsys_col = "OpSys_" + opsys

    if company_col in input_df.columns:
        input_df[company_col] = 1

    if processor_col in input_df.columns:
        input_df[processor_col] = 1

    if memory_col in input_df.columns:
        input_df[memory_col] = 1

    if opsys_col in input_df.columns:
        input_df[opsys_col] = 1

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(input_scaled)

    st.success(f"Predicted Laptop Price: ₹{prediction[0]:,.2f}")