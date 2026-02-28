import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# STEP 1: Load real and synthetic data
real_df = pd.read_csv("eye_features_labeled.csv")
synthetic_df = pd.read_csv("synthetic_eye_data_3lakhs.csv")  # Make sure this file exists

# STEP 2: Combine datasets
combined_df = pd.concat([real_df, synthetic_df], ignore_index=True)

# STEP 3: Define feature columns
features = ['aspect_ratio', 'dominant_hue', 'redness', 'white_area', 'sharpness']

# STEP 4: Normalize the features
scaler = MinMaxScaler()
combined_df[features] = scaler.fit_transform(combined_df[features])

# STEP 5: Save normalized dataset
combined_df.to_csv("combined_normalized_eye_data.csv", index=False)

print("✅ Combined and normalized dataset saved as 'combined_normalized_eye_data.csv'")
