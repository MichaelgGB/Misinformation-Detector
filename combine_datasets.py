"""
Combine True.csv and Fake.csv into a clean training dataset.
"""
import pandas as pd

print('Loading datasets...')
true_df = pd.read_csv('True.csv')
fake_df = pd.read_csv('Fake.csv')

# Add labels
true_df['label'] = 0  # 0 = real/true
fake_df['label'] = 1  # 1 = fake

# Combine datasets
combined = pd.concat([true_df, fake_df], ignore_index=True)

# Shuffle
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

# Create clean dataset with columns our pipeline expects
# Keep title as headline, text as content_body
final_df = pd.DataFrame({
    'headline': combined['title'],
    'content_body': combined['text'],
    'source': combined['subject'],
    'label': combined['label']
})

# Save
final_df.to_csv('training_data.csv', index=False)

print(f'Combined dataset created!')
print(f'Total articles: {len(final_df):,}')
print(f'Real (label=0): {(final_df["label"]==0).sum():,}')
print(f'Fake (label=1): {(final_df["label"]==1).sum():,}')
print(f'Saved to: training_data.csv')
