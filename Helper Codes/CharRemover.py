import pandas as pd
import re

# Load the dataset
file_path = "augmented_complaints_back_translation.csv"
df = pd.read_csv(file_path, dtype=str)  # Read as strings to avoid datatype issues

# Function to remove special characters from the Complaint Text field
def clean_text(text):
    if pd.isna(text):  # Check if text is NaN
        return text
    return re.sub(r'[^a-zA-Z0-9\s]', '', text)  # Keep only letters, numbers, and spaces

# Apply cleaning to the Complaint Text column
df['Complaint Text'] = df['Complaint Text'].apply(clean_text)

# Remove rows with any null values
df_cleaned = df.dropna()

# Save the cleaned dataset
output_file = "cleaned_complaints1.csv"
df_cleaned.to_csv(output_file, index=False)

print(f"Cleaning complete! Saved as {output_file}")
