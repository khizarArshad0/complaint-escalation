import pandas as pd
import random
import nltk
import nlpaug.augmenter.word as naw
from nltk.corpus import wordnet
from tqdm import tqdm  # Progress bar

# Download required NLTK resources
nltk.download("wordnet")
nltk.download("omw-1.4")

# Load the dataset
file_path = "cleaned_dataset2.csv"
df = pd.read_csv(file_path, dtype=str)

# Initialize NLP Augmenters
synonym_aug = naw.SynonymAug(aug_src="wordnet")  # Synonym replacement
paraphrase_aug = naw.ContextualWordEmbsAug(model_path="distilbert-base-uncased", action="substitute")  # Paraphrasing
shuffle_aug = naw.RandomWordAug(action="swap")  # Word shuffling

def augment_text(text):
    """Applies random NLP augmentation techniques."""
    choice = random.choice(["synonym", "paraphrase", "shuffle"])
    
    if choice == "synonym":
        return synonym_aug.augment(text)
    elif choice == "paraphrase":
        return paraphrase_aug.augment(text)
    elif choice == "shuffle":
        return shuffle_aug.augment(text)
    
    return text  # Fallback

# Create a copy of the dataset with augmented text
new_rows = []
for _, row in tqdm(df.iterrows(), total=len(df), desc="Augmenting Data"):
    augmented_text = augment_text(row["Complaint Text"])
    new_row = row.copy()
    new_row["Complaint Text"] = augmented_text
    new_rows.append(new_row)

# Convert to DataFrame and combine with original
df_augmented = pd.DataFrame(new_rows)
df_combined = pd.concat([df, df_augmented], ignore_index=True)

# Save the new dataset
augmented_file = "augmented_complaints_full.csv"
df_combined.to_csv(augmented_file, index=False)

print(f"✅ Data augmentation complete! Saved as {augmented_file}")
