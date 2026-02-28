import pandas as pd
real_df = pd.read_csv("eye_features_labeled.csv")
synthetic_df = pd.read_csv("synthetic_eye_data_3lakhs.csv")
combined = pd.concat([real_df, synthetic_df], ignore_index=True)
combined.to_csv("combined_eye_data_for_matlab.csv", index=False)
