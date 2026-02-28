import pandas as pd
import numpy as np

# Load original dataset
df = pd.read_csv("eye_features_labeled.csv")

# Features to use
features = ['aspect_ratio', 'dominant_hue', 'redness', 'white_area', 'sharpness']
labels = df['label'].unique()

# Number of synthetic samples per class
samples_per_class = 25 # You can increase to 1000000 if needed

# Feature boundaries for clipping
bounds = {
    'aspect_ratio': (2.5, 5.5),
    'dominant_hue': (0, 180),
    'redness': (30, 160),
    'white_area': (0.0001, 0.02),
    'sharpness': (30, 1500)
}

synthetic_data = []

# Loop through each label group
for label in labels:
    class_data = df[df['label'] == label][features]
    mean = class_data.mean()
    std = class_data.std()

    # Generate features
    for _ in range(samples_per_class):
        row = []
        for feature in features:
            # Controlled noise-based generation
            val = np.random.normal(loc=mean[feature], scale=std[feature])
            val = np.clip(val, *bounds[feature])
            if feature == 'dominant_hue':
                val = int(val)  # round hue to int
            else:
                val = round(val, 4)
            row.append(val)
        row.append(label)
        synthetic_data.append(row)

# Convert to DataFrame
synthetic_df = pd.DataFrame(synthetic_data, columns=features + ['label'])

# Save the dataset
synthetic_df.to_csv("synthetic_eye_data_3lakhs.csv", index=False)
print(f"✅ Generated {len(synthetic_df)} high-quality synthetic samples to 'synthetic_eye_data_3lakhs.csv'")
