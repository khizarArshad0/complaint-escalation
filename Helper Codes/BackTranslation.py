import pandas as pd
import random
from tqdm import tqdm
from deep_translator import GoogleTranslator

# Load dataset
file_path = "cleaned_complaints1.csv"
df = pd.read_csv(file_path, dtype=str)

# Define translation languages (Intermediate step)
languages = ["fr", "es", "de", "it"]  # French, Spanish, German, Italian

def back_translate(text):
    """Translates text to a random language and back to English."""
    try:
        lang = random.choice(languages)  # Choose a random intermediate language
        translated = GoogleTranslator(source="auto", target=lang).translate(text)
        back_translated = GoogleTranslator(source=lang, target="en").translate(translated)
        return back_translated
    except Exception as e:
        print(f"Translation error: {e}")
        return text  # Return original if translation fails

# Create new augmented rows
new_rows = []
for _, row in tqdm(df.iterrows(), total=len(df), desc="Back Translating"):
    augmented_text = back_translate(row["Complaint Text"])
    new_row = row.copy()
    new_row["Complaint Text"] = augmented_text
    new_rows.append(new_row)

# Convert to DataFrame and combine with original
df_augmented = pd.DataFrame(new_rows)
df_combined = pd.concat([df, df_augmented], ignore_index=True)

# Save new dataset
augmented_file = "augmented_complaints_back_translation.csv"
df_combined.to_csv(augmented_file, index=False)

print(f"✅ Back translation complete! Saved as {augmented_file}")
