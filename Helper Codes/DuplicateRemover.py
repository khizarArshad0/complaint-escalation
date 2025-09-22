import pandas as pd

# Load the dataset
file_path = "40002.csv"
df = pd.read_csv(file_path, dtype=str)  # Read as strings to avoid datatype issues

# Drop the 'Complaint ID' column
df = df.drop(columns=['Complaint ID'], errors='ignore')

# Drop duplicate rows (keeping only the first occurrence)
df_unique = df.drop_duplicates()

# Save the cleaned dataset
output_file = "cleaned_dataset3.csv"
df_unique.to_csv(output_file, index=False)

print(f"Duplicate removal complete! Saved as {output_file}")
