import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
# ... rest of your imports
# # 1. Load Dataset
true_df = pd.read_csv('data/True.csv')
fake_df = pd.read_csv('data/Fake.csv')

# Remove extra spaces from column names
true_df.columns = true_df.columns.str.strip()
fake_df.columns = fake_df.columns.str.strip()

# Combine and shuffle
df = pd.concat([true_df, fake_df]).sample(frac=1).reset_index(drop=True)

# AUTO-DETECT COLUMN: This finds the right column even if it's not named 'text'
possible_names = ['text', 'content', 'body', 'articles', 'statement']
text_column = next((col for col in possible_names if col in df.columns), None)

if text_column is None:
    print(f"Error: Could not find text column. Available columns are: {df.columns}")
else:
    print(f"Using '{text_column}' as the data column.")
    x_train, x_test, y_train, y_test = train_test_split(df[text_column], df['label'], test_size=0.2, random_state=7)