import pandas as pd

# Load the dataset
file_path = "cleaned_complaints1.csv"
df = pd.read_csv(file_path, dtype=str)  # Read as strings to avoid datatype issues

# Strip whitespace and treat empty strings as NaN
df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)  # Remove leading/trailing spaces
df.replace("", pd.NA, inplace=True)  # Convert empty strings to NaN

# Drop rows where any column has a null (NaN) value
df_cleaned = df.dropna()

# Save the cleaned dataset
output_file = "cleaned_dataset2.csv"
df_cleaned.to_csv(output_file, index=False)

print(f"Null and empty-space-filled row removal complete! Saved as {output_file}")
