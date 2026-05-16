import gradio as gr
import pandas as pd
import pickle
import numpy as np


with open("health_insurance_gb_pipeline.pkl", "rb") as f:
    model = pickle.load(f)
    
    
def predict_insurance_charges(age, sex, bmi, children, smoker, region):
    input_data = {
        'age': [int(age)],
        'sex': [sex.lower()],
        'bmi': [float(bmi)],
        'children': [int(children)],
        'smoker': [smoker.lower()],
        'region': [region.lower()]
    }
    
    input_df = pd.DataFrame(input_data)
    
    input_df['obese_smoker'] = np.where((input_df['bmi'] >= 30) & (input_df['smoker'] == 'yes'), 1, 0)
    
    prediction = model.predict(input_df)[0]
    
    return f"${prediction:,.2f}"

interface = gr.Interface(
    fn=predict_insurance_charges,
    inputs=[
        gr.Slider(minimum=18, maximum=100, step=1, value=30, label="Age"),
        gr.Dropdown(choices=["female", "male"], value="female", label="Sex"),
        gr.Number(value=25.0, label="BMI (Body Mass Index)"),
        gr.Dropdown(choices=["0", "1", "2", "3", "4", "5+"], value="0", label="Number of Children"),
        gr.Radio(choices=["yes", "no"], value="no", label="Do you smoke?"),
        gr.Dropdown(choices=["southwest", "southeast", "northwest", "northeast"], value="southwest", label="Region")
    ],
    outputs="text",
    title="Medical Insurance Cost Predictor",
)

interface.launch(share=True)