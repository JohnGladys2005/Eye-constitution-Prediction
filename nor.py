from sklearn.preprocessing import MinMaxScaler
import pandas as pd

df = pd.read_csv("eye_features_labeled.csv")
features = ['aspect_ratio', 'dominant_hue', 'redness', 'white_area', 'sharpness']

scaler = MinMaxScaler()
df[features] = scaler.fit_transform(df[features])

df.to_csv("cnormalized_for_input_image.csv", index=False)
print("✅ Normalized data saved.")
