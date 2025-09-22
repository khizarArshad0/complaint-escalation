import pandas as pd
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import random
from tqdm import tqdm

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

def load_data(file_path):
    """Load the CSV data."""
    df = pd.read_csv(file_path)
    # Drop the Complaint ID column
    if 'Complaint ID' in df.columns:
        df = df.drop('Complaint ID', axis=1)
    return df

def setup_model():
    """Set up the GPT-2 model for better text generation."""
    model_name = "gpt2-medium"  # Using a more powerful model for better quality
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    # Add padding token to fix the warnings
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(model_name)
    return model, tokenizer

def generate_synthetic_text(text, category, model, tokenizer, device, num_variations=1):
    """Generate variations of the input text using GPT-2."""
    variations = []
    
    # Create different prompt templates specific to funeral services
    prompts = [
        f"The following is a customer complaint about {category.lower()} services at a funeral home: {text} Similar complaint: ",
        f"A dissatisfied customer wrote this about {category.lower()} services in the funeral industry: {text} Another complaint in the same category: ",
        f"Customer feedback regarding {category.lower()} at a burial service: {text} A similar issue reported: ",
        f"Complaint about {category.lower()} during funeral arrangements: {text} Another customer reported: "
    ]
    
    for _ in range(num_variations):
        try:
            # Select a random prompt template
            prompt = random.choice(prompts)
            
            inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512)
            # Move inputs to the correct device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Generate text
            outputs = model.generate(
                inputs["input_ids"],  # ✅ Correct way to access input_ids
                attention_mask=inputs["attention_mask"], 
                max_length=200,
                min_length=50,
                do_sample=True,
                temperature=0.9,
                top_p=0.92,
                top_k=50,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                num_return_sequences=1,
                pad_token_id=tokenizer.eos_token_id  # Explicitly set pad token ID
            )
            
            # Decode the generated text
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the newly generated part
            if prompt in generated_text:
                new_text = generated_text.split(prompt)[1].strip()
            else:
                new_text = generated_text[len(prompt):].strip()
            
            # Clean up the generated text
            if ".\n" in new_text:
                new_text = new_text.split(".\n")[0] + "."
            
            # Trim to first 1-3 sentences for coherence
            sentences = new_text.split(". ")
            if len(sentences) > 3:
                new_text = ". ".join(sentences[:random.randint(1, 3)]) + "."
            
            # Check for quality
            if (len(new_text) > 20 and 
                new_text != text and 
                "funeral" in (new_text.lower() + prompt.lower()) and
                not any(new_text.count(phrase) > 1 for phrase in new_text.split() if len(phrase) > 3)):
                variations.append(new_text)
        except Exception as e:
            print(f"Error generating text: {str(e)}")
            continue
    
    return variations

def create_category_specific_variations(row, model, tokenizer, device, num_variations):
    """Create variations that are specific to the category."""
    category = row['Category']
    complaint_text = row['Complaint Text']
    severity = row['Severity']
    
    # Define category-specific keywords to include
    category_keywords = {
        'Graveyard': ['grave', 'burial plot', 'headstone', 'cemetery', 'maintenance', 'plot', 'grounds'],
        'Morgue': ['body', 'preparation', 'viewing', 'embalming', 'storage', 'remains', 'morgue'],
        'Caterer': ['food', 'catering', 'reception', 'meal', 'refreshment', 'service', 'beverage'],
        'Transporter': ['hearse', 'transport', 'vehicle', 'late', 'transfer', 'driver', 'procession'],
        'Monetary': ['cost', 'payment', 'refund', 'charge', 'fee', 'expense', 'billing', 'overcharge']
    }
    
    # Generate variations
    variations = generate_synthetic_text(
        complaint_text, 
        category,
        model, 
        tokenizer,
        device,
        num_variations=num_variations
    )
    
    new_rows = []
    for var_text in variations:
        # Ensure the variation includes at least one category-specific keyword
        if not any(keyword in var_text.lower() for keyword in category_keywords.get(category, [])):
            keyword = random.choice(category_keywords.get(category, ['service']))
            aug_sentences = [
                f"This issue with the {keyword} was unacceptable.",
                f"I was especially disappointed with the {keyword}.",
                f"The {keyword} did not meet our expectations.",
                f"They need to improve their {keyword} services."
            ]
            var_text += " " + random.choice(aug_sentences)
        
        new_rows.append({
            'Category': category,
            'Complaint Text': var_text,
            'Severity': severity
        })
    
    return new_rows

def expand_dataset(df, model, tokenizer, device, multiplier=2):
    """Expand the dataset by generating synthetic variations of each complaint."""
    original_count = len(df)
    target_count = original_count * multiplier
    
    # Calculate how many variations to generate per complaint
    variations_per_complaint = int(np.ceil((target_count - original_count) / original_count))
    
    all_new_rows = []
    
    # For each complaint, generate synthetic variations
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating synthetic data"):
        new_rows = create_category_specific_variations(
            row,
            model,
            tokenizer,
            device,
            variations_per_complaint
        )
        all_new_rows.extend(new_rows)
    
    # Create a dataframe with the new rows
    new_df = pd.DataFrame(all_new_rows)
    
    # Combine with the original dataframe
    expanded_df = pd.concat([df, new_df], ignore_index=True)
    
    return expanded_df

def drop_duplicates_and_save(df, output_path):
    """Drop duplicate rows and save the result."""
    # Drop exact duplicates
    df_no_duplicates = df.drop_duplicates(subset=['Complaint Text'], keep='first')
    
    # Save to CSV
    df_no_duplicates.to_csv(output_path, index=False)
    
    return df_no_duplicates

def main():
    # File paths
    input_file = "/kaggle/input/dataset3/cleaned_dataset3.csv"  # Change this to your input file path
    output_file = "expanded_complaints2.csv"  # Change this to your desired output file path
    
    # Load data
    df = load_data(input_file)
    
    # Validate categories
    valid_categories = ['Graveyard', 'Morgue', 'Caterer', 'Transporter', 'Monetary']
    if not all(category in valid_categories for category in df['Category'].unique()):
        print("Warning: Some categories in the dataset don't match the expected funeral service categories.")
        print(f"Expected categories: {valid_categories}")
        print(f"Found categories: {df['Category'].unique()}")
    
    # Display initial info
    print(f"Original dataset: {len(df)} rows")
    
    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Set up model
    print("Setting up GPT-2 model...")
    model, tokenizer = setup_model()
    model = model.to(device)  # Move model to the appropriate device
    
    # Expand dataset
    print("Generating synthetic data...")
    expanded_df = expand_dataset(df, model, tokenizer, device, multiplier=3)  # Generate 3x the original data
    
    # Drop duplicates and save
    print("Removing duplicates and saving...")
    final_df = drop_duplicates_and_save(expanded_df, output_file)
    
    # Display final info
    print(f"Final dataset: {len(final_df)} rows")
    print(f"Expansion ratio: {len(final_df) / len(df):.2f}x")
    
    # Show samples from each category
    print("\nSample of original and synthetic data by category:")
    for category in valid_categories:
        category_df = df[df['Category'] == category]
        if len(category_df) > 0:
            original = category_df.iloc[0]['Complaint Text']
            
            synthetic_examples = final_df[
                (final_df['Category'] == category) & 
                (final_df['Complaint Text'] != original)
            ]
            
            if len(synthetic_examples) > 0:
                synthetic = synthetic_examples.iloc[0]['Complaint Text']
                
                print(f"\nCategory: {category}")
                print(f"Original: {original}")
                print(f"Synthetic: {synthetic}")

if __name__ == "__main__":
    main()