import csv
from flask import Flask, render_template,request,redirect,url_for
import diseaseprediction
#import mySQLdb

app = Flask(__name__)
#conn = MySQLdb.connect(host='localhost',user='root',password='',db='disease_database')

# Import the list of target symptoms from diseaseprediction
from diseaseprediction import TARGET_SYMPTOMS

# Use only the symptoms that are actually used in the model
symptoms = TARGET_SYMPTOMS

@app.route('/', methods=['GET'])
def dropdown():
        return render_template('default.html', symptoms=symptoms)

@app.route('/predict', methods=['POST'])
def disease_predict():
    if request.method == 'POST':
        # Get symptoms from form
        selected_symptoms = []
        for i in range(1, 6):
            symptom = request.form.get(f'Symptom{i}')
            if symptom and symptom != 'Select Symptom':
                selected_symptoms.append(symptom)
        
        if not selected_symptoms:
            return render_template('default.html', 
                                error='Please select at least one symptom',
                                symptoms=symptoms)
        
        try:
            # Get predictions
            predictions = diseaseprediction.predict_disease(selected_symptoms, top_n=1)  # Get only the top prediction
            
            if not predictions:
                return render_template('default.html', 
                                     error='No prediction available for the selected symptoms',
                                     symptoms=symptoms)
            
            # Get the most likely disease and its severity
            disease, _ = predictions[0]  # We only care about the disease name
            severity = get_disease_severity(disease)
            
            return render_template('default.html',
                                 result=disease,
                                 severity=severity,
                                 symptoms_selected=selected_symptoms,
                                 symptoms=symptoms)
            
        except Exception as e:
            return render_template('default.html',
                                 error=f'Error: {str(e)}',
                                 symptoms=symptoms)

def get_disease_severity(disease_name):
    """Categorize disease severity for UI display"""
    severe_diseases = [
        'Pneumonia', 'Tuberculosis', 'Lung Cancer', 'Heart Failure', 
        'Coronary Artery Disease', 'Chronic Kidney Disease', 'COVID-19',
        'Malaria', 'Dengue Fever', 'Typhoid Fever', 'HIV/AIDS',
        'Tuberculosis (TB)', 'Viral Hepatitis', 'Hepatitis B', 'Hepatitis C'
    ]
    
    moderate_diseases = [
        'Bronchitis', 'Asthma', 'Peptic Ulcer', 'Hepatitis B', 
        'Hepatitis C', 'HIV/AIDS', 'Diabetes', 'Rheumatoid Arthritis',
        'Influenza (Flu)', 'Common Cold', 'Urinary Tract Infection',
        'Urinary Tract Infections (UTIs)', 'Staphylococcus (Staph) infections',
        'E. coli infections', 'Chlamydia'
    ]
    
    if disease_name in severe_diseases:
        return 'danger'
    elif disease_name in moderate_diseases:
        return 'warning'
    else:
        return 'info'

# @app.route('/default')
# def default():
#         return render_template('includes/default.html')
 


@app.route('/drug', methods=['POST'])
def drugs():
    medicine = request.form['medicine']
    return render_template('homepage.html',medicine=medicine,symptoms=symptoms)

if __name__ == '__main__':
    app.run(debug=True)
