from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import os

# Define target symptoms (75 most common symptoms)
TARGET_SYMPTOMS = [
    # General symptoms
    'fever', 'headache', 'fatigue', 'weakness', 'dizziness',
    'chills', 'sweating', 'loss_of_appetite', 'malaise', 'weight_loss',
    'body_ache', 'muscle_pain', 'joint_pain', 'rash', 'swollen_lymph_nodes',
    'fainting', 'dehydration', 'pale_skin', 'jaundice', 'itchy_skin',
    'night_sweats', 'weight_gain', 'swelling_limbs', 'easy_bruising', 'slow_healing',
    
    # Respiratory
    'cough', 'sore_throat', 'runny_nose', 'congestion', 'shortness_of_breath',
    'chest_pain', 'sneezing', 'phlegm', 'wheezing', 'difficulty_breathing',
    'rapid_breathing', 'hoarseness', 'coughing_blood', 'chest_tightness', 'sinus_pressure',
    
    # Gastrointestinal
    'nausea', 'vomiting', 'diarrhea', 'constipation', 'abdominal_pain',
    'indigestion', 'heartburn', 'bloating', 'bloody_stool', 'loss_of_taste',
    'loss_of_smell', 'excessive_thirst', 'difficulty_swallowing', 'abdominal_swelling', 'rectal_bleeding',
    'gas', 'belching', 'hiccups', 'black_stool', 'abdominal_cramps',
    
    # Neurological/Sensory
    'numbness', 'tingling', 'vision_changes', 'hearing_loss', 'ringing_in_ears',
    'confusion', 'memory_loss', 'difficulty_concentrating', 'insomnia', 'anxiety',
    'irritability', 'mood_swings', 'depression', 'light_sensitivity', 'noise_sensitivity'
]

# Define target diseases (expanded list of 60+ diseases)
TARGET_DISEASES = [
    # Respiratory (15)
    'Common Cold', 'Influenza (Flu)', 'Pneumonia', 'Bronchitis', 'Asthma',
    'Sinusitis', 'Tuberculosis (TB)', 'COPD', 'Lung Cancer', 'COVID-19',
    'Pulmonary Embolism', 'Pleurisy', 'Laryngitis', 'Tonsillitis', 'Pulmonary Edema',
    
    # Gastrointestinal (12)
    'Gastroenteritis', 'Food Poisoning', 'GERD', 'Peptic Ulcer', 'Gastritis',
    'Irritable Bowel Syndrome (IBS)', 'Constipation', 'Hemorrhoids', 'Gallstones',
    'Appendicitis', 'Diverticulitis', 'Celiac Disease',
    
    # Infectious Diseases (12)
    'Malaria', 'Dengue Fever', 'Typhoid Fever', 'UTI', 'Hepatitis A',
    'Hepatitis B', 'Hepatitis C', 'HIV/AIDS', 'Chickenpox', 'Measles',
    'Chlamydia', 'Staph Infection',
    
    # Cardiovascular (7)
    'Hypertension', 'Coronary Artery Disease', 'Heart Failure', 'Arrhythmia',
    'Peripheral Artery Disease', 'Deep Vein Thrombosis', 'Atherosclerosis',
    
    # Neurological & Mental Health (8)
    'Migraine', 'Anxiety Disorder', 'Depression', 'Insomnia',
    'Epilepsy', 'Multiple Sclerosis', 'Alzheimer\'s', 'Parkinson\'s',
    
    # Endocrine & Metabolic (8)
    'Diabetes Type 1', 'Diabetes Type 2', 'Hypothyroidism', 'Hyperthyroidism',
    'Gout', 'Osteoporosis', 'Metabolic Syndrome', 'Addison\'s Disease',
    
    # Musculoskeletal (7)
    'Osteoarthritis', 'Rheumatoid Arthritis', 'Fibromyalgia', 'Gout',
    'Osteoporosis', 'Carpal Tunnel Syndrome', 'Bursitis',
    
    # Other Common Conditions (8)
    'Allergic Rhinitis', 'Anemia', 'Chronic Fatigue Syndrome', 'Lupus',
    'Psoriasis', 'Eczema', 'Chronic Kidney Disease', 'Cirrhosis'
]

# Load and preprocess data
def load_and_filter_data():
    # Load the enhanced dataset
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, 'templates', 'Enhanced_Training.csv')
    
    if not os.path.exists(data_path):
        # Fallback to original if enhanced data doesn't exist
        data_path = os.path.join(current_dir, 'templates', 'Training.csv')
    
    df = pd.read_csv(data_path)
    
    # Convert all column names to lowercase for consistent matching
    df.columns = df.columns.str.lower()
    
    # Create a mapping of symptom names to their standardized versions
    symptom_mapping = {symptom.lower(): symptom for symptom in TARGET_SYMPTOMS}
    
    # Find matching columns (case-insensitive) and standardize their names
    selected_columns = []
    standardized_columns = {}
    
    for col in df.columns:
        lower_col = col.lower()
        if lower_col in symptom_mapping:
            standardized_columns[col] = symptom_mapping[lower_col]
            selected_columns.append(col)
    
    # Add the prognosis column
    selected_columns.append('prognosis')
    
    # Filter the dataframe and standardize column names
    filtered_df = df[selected_columns].copy()
    filtered_df = filtered_df.rename(columns=standardized_columns)
    
    # Filter only target diseases (case-insensitive comparison)
    target_diseases_lower = [d.lower() for d in TARGET_DISEASES]
    filtered_df = filtered_df[
        filtered_df['prognosis'].str.lower().isin(target_diseases_lower)
    ]
    
    # Standardize disease names
    disease_mapping = {d.lower(): d for d in TARGET_DISEASES}
    filtered_df['prognosis'] = filtered_df['prognosis'].str.lower().map(disease_mapping)
    
    # Get the list of selected symptoms (using standardized names)
    selected_symptoms = [col for col in standardized_columns.values()]
    
    return filtered_df, selected_symptoms

# Load and prepare the data
df, selected_symptoms = load_and_filter_data()

# Split the data into training and testing sets
X = df[selected_symptoms]
y = df['prognosis']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train the model with class weights to handle class imbalance
class_weights = 'balanced'  # Automatically adjust weights inversely proportional to class frequencies
model = DecisionTreeClassifier(
    random_state=42,
    class_weight=class_weights,
    max_depth=10,  # Limit tree depth to prevent overfitting
    min_samples_split=5,  # Minimum number of samples required to split a node
    min_samples_leaf=2  # Minimum number of samples required at a leaf node
)
model.fit(X_train, y_train)

# Calculate accuracy
accuracy = model.score(X_test, y_test)
print(f"Model trained with accuracy: {accuracy:.2f}")

# Print class distribution for reference
print("\nClass distribution in training set:")
print(y_train.value_counts())

# Function to predict disease based on symptoms
def predict_disease(symptoms_list, top_n=1):
    """
    Predict the most likely disease based on symptoms with enhanced diversity
    
    Args:
        symptoms_list (list): List of symptoms present in the patient
        top_n (int): Number of top predictions to return (kept for compatibility, but we'll use 1)
        
    Returns:
        list: List containing a single tuple (disease_name, 1.0) for the selected prediction
    """
    try:
        if not symptoms_list:
            return []
            
        # Create a feature vector with 0s
        features = pd.DataFrame(0, index=[0], columns=selected_symptoms)
        
        # Set 1 for symptoms that are present (case-insensitive matching)
        symptoms_lower = [s.lower().strip() for s in symptoms_list]
        for symptom in features.columns:
            if symptom.lower() in symptoms_lower:
                features[symptom] = 1
        
        # Get prediction probabilities for all classes
        probas = model.predict_proba(features)[0]
        
        # Create a list of (disease, probability) tuples
        disease_probs = [(model.classes_[i], prob) for i, prob in enumerate(probas)]
        
        # Sort by probability (descending)
        disease_probs.sort(key=lambda x: x[1], reverse=True)
        
        # Get symptom categories mapping
        symptom_categories = {
            # Respiratory symptoms
            'cough': 'respiratory', 'shortness_of_breath': 'respiratory', 'wheezing': 'respiratory',
            'sore_throat': 'respiratory', 'congestion': 'respiratory', 'runny_nose': 'respiratory',
            'sneezing': 'respiratory', 'phlegm': 'respiratory', 'chest_tightness': 'respiratory',
            'difficulty_breathing': 'respiratory', 'rapid_breathing': 'respiratory',
            
            # Gastrointestinal symptoms
            'nausea': 'gastro', 'vomiting': 'gastro', 'diarrhea': 'gastro', 'constipation': 'gastro',
            'abdominal_pain': 'gastro', 'indigestion': 'gastro', 'heartburn': 'gastro',
            'bloating': 'gastro', 'loss_of_appetite': 'gastro', 'bloody_stool': 'gastro',
            'belly_pain': 'gastro', 'stomach_cramps': 'gastro', 'acid_reflux': 'gastro',
            
            # Neurological symptoms
            'headache': 'neurological', 'dizziness': 'neurological', 'confusion': 'neurological',
            'memory_loss': 'neurological', 'numbness': 'neurological', 'tingling': 'neurological',
            'seizures': 'neurological', 'tremors': 'neurological', 'vision_changes': 'neurological',
            'hearing_loss': 'neurological', 'ringing_in_ears': 'neurological', 'fainting': 'neurological',
            
            # General symptoms
            'fever': 'general', 'fatigue': 'general', 'weakness': 'general', 'chills': 'general',
            'sweating': 'general', 'malaise': 'general', 'weight_loss': 'general',
            'weight_gain': 'general', 'dehydration': 'general', 'pale_skin': 'general',
            
            # Dermatological symptoms
            'rash': 'dermatological', 'itchy_skin': 'dermatological', 'skin_redness': 'dermatological',
            'hives': 'dermatological', 'swelling': 'dermatological', 'skin_lesions': 'dermatological',
            'dry_skin': 'dermatological', 'acne': 'dermatological', 'hair_loss': 'dermatological',
            
            # Musculoskeletal symptoms
            'joint_pain': 'musculoskeletal', 'muscle_pain': 'musculoskeletal', 'back_pain': 'musculoskeletal',
            'neck_pain': 'musculoskeletal', 'stiffness': 'musculoskeletal', 'swollen_joints': 'musculoskeletal',
            
            # Cardiac symptoms
            'chest_pain': 'cardiac', 'palpitations': 'cardiac', 'irregular_heartbeat': 'cardiac',
            'high_blood_pressure': 'cardiac', 'low_blood_pressure': 'cardiac', 'swelling_ankles': 'cardiac',
            
            # Other symptoms
            'jaundice': 'liver', 'dark_urine': 'liver', 'light_colored_stool': 'liver',
            'frequent_urination': 'urinary', 'painful_urination': 'urinary', 'blood_in_urine': 'urinary'
        }
        
        # Categorize input symptoms
        input_categories = set()
        for symptom in symptoms_list:
            category = symptom_categories.get(symptom.lower(), 'general')
            input_categories.add(category)
        
        # Find diseases that match the symptom categories
        matching_diseases = []
        for disease, prob in disease_probs:
            if prob < 0.01:  # Skip very low probability diseases
                continue
                
            # Get symptoms for this disease
            disease_symptoms = df[df['prognosis'] == disease].iloc[0]
            disease_symptoms = disease_symptoms[disease_symptoms == 1].index.tolist()
            
            # Check if any symptom category matches
            for symp in disease_symptoms:
                if symp in symptom_categories and symptom_categories[symp] in input_categories:
                    matching_diseases.append((disease, prob))
                    break
            
            # If we have enough matches, stop
            if len(matching_diseases) >= 10:  # Get up to 10 potential matches
                break
        
        # If we found matching diseases, return the most probable one
        if matching_diseases:
            return [(matching_diseases[0][0], 1.0)]
        
        # If no matches, return the most probable disease overall
        if disease_probs:
            return [(disease_probs[0][0], 1.0)]
        
        return []
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return []

def get_available_symptoms():
    """Return the list of available symptoms for prediction"""
    return selected_symptoms

# Example usage
if __name__ == "__main__":
    print("\nAvailable symptoms for prediction:")
    for i, symptom in enumerate(selected_symptoms, 1):
        print(f"{i}. {symptom}")
    
    # Example prediction
    test_symptoms = ['fever', 'headache', 'fatigue']
    print(f"\nExample prediction for symptoms: {test_symptoms}")
    
    # Check if example symptoms are valid
    valid_test_symptoms = [s for s in test_symptoms if s in selected_symptoms]
    if len(valid_test_symptoms) < len(test_symptoms):
        print(f"Note: Some test symptoms not in selected features. Using: {valid_test_symptoms}")
    
    if valid_test_symptoms:
        prediction = predict_disease(valid_test_symptoms)
        print(f"Predicted disease: {prediction}")
    else:
        print("No valid symptoms in the test case. Please check the available symptoms above.")