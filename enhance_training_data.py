import pandas as pd
import numpy as np
from collections import defaultdict

# Load the original training data
try:
    df = pd.read_csv('templates/Training.csv')
    print("Original data shape:", df.shape)
    
    # Get all symptom columns (all columns except the last one which is 'prognosis')
    symptom_cols = df.columns[:-1]
    
    # Group by disease and calculate symptom frequencies
    disease_symptoms = defaultdict(list)
    for disease in df['prognosis'].unique():
        disease_df = df[df['prognosis'] == disease]
        symptom_freq = disease_df[symptom_cols].sum().sort_values(ascending=False)
        disease_symptoms[disease] = symptom_freq[symptom_freq > 0].index.tolist()
    
    # Create enhanced data with more balanced representation
    enhanced_rows = []
    
    # For each disease, create multiple variations of symptom combinations
    for disease, symptoms in disease_symptoms.items():
        # Ensure each disease has at least 10 variations
        num_variations = max(10, len(df[df['prognosis'] == disease]))
        
        for _ in range(num_variations):
            # Randomly select 3-7 symptoms for this variation
            num_symptoms = np.random.randint(3, min(8, len(symptoms) + 1))
            selected_symptoms = np.random.choice(symptoms, num_symptoms, replace=False)
            
            # Create a row with 1s for selected symptoms
            row = {col: 0 for col in df.columns}
            row['prognosis'] = disease
            for symptom in selected_symptoms:
                row[symptom] = 1
            
            enhanced_rows.append(row)
    
    # Create new DataFrame with enhanced data
    enhanced_df = pd.DataFrame(enhanced_rows)
    
    # Shuffle the data
    enhanced_df = enhanced_df.sample(frac=1).reset_index(drop=True)
    
    # Save the enhanced data
    enhanced_df.to_csv('templates/Enhanced_Training.csv', index=False)
    print("Enhanced data shape:", enhanced_df.shape)
    print("Enhanced data saved to templates/Enhanced_Training.csv")
    
    # Print disease distribution
    print("\nDisease distribution in enhanced data:")
    print(enhanced_df['prognosis'].value_counts())
    
except Exception as e:
    print("Error:", str(e))
