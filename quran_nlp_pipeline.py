"""
Holy Quran Text Analysis and NLP Pipeline
=========================================
This script provides a comprehensive, production-grade NLP and Data Analysis pipeline 
for exploring the Holy Quran dataset.

It is structured into five core phases:
1. Data Loading & Inspection (handling UTF-8 encoding for Arabic text)
2. Exploratory Data Analysis (EDA) & Visualizations (verse length distributions, top Surahs)
3. NLP Preprocessing Pipeline (Arabic cleaning, diacritics removal, English/translation cleaning)
4. Text Mining & Feature Extraction (N-grams, TF-IDF Vectorization)
5. Advanced Topic Modeling (Latent Dirichlet Allocation - LDA)

Dependencies: pandas, numpy, matplotlib, seaborn, nltk, scikit-learn
"""

import os
import re
import csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# NLP Libraries
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Machine Learning / Feature Extraction
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Ensure NLTK resources are available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

# Set visual styles for Matplotlib & Seaborn
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.family'] = 'sans-serif'


# ==========================================
# PHASE 1: DATA LOADING & INSPECTION
# ==========================================

def load_and_inspect_data(file_path):
    """
    Loads the Holy Quran dataset from a CSV/text file with pipe '|' delimiter.
    Handles UTF-8 encoding for Arabic text and performs structural checks.
    """
    print("=== PHASE 1: DATA LOADING & INSPECTION ===")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at: {file_path}")
        
    print(f"Loading dataset from: {file_path} ...")
    
    # Load using pipe delimiter since standard Quran CSV datasets use pipe separation
    # to avoid conflict with commas in translation texts.
    try:
        df = pd.read_csv(
            file_path, 
            sep='|', 
            names=['Surah_Num', 'Ayah_Num', 'Text'], 
            encoding='utf-8', 
            quoting=csv.QUOTE_MINIMAL
        )
    except Exception as e:
        print(f"Error loading CSV with standard separator. Trying fallback: {e}")
        # Fallback to reading file lines manually if there are formatting discrepancies
        rows = []
        with open(file_path, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='|')
            for row in reader:
                if len(row) >= 3:
                    rows.append(row[:3])
        df = pd.DataFrame(rows, columns=['Surah_Num', 'Ayah_Num', 'Text'])
        
    # Convert numerical columns to correct types
    df['Surah_Num'] = pd.to_numeric(df['Surah_Num'], errors='coerce')
    df['Ayah_Num'] = pd.to_numeric(df['Ayah_Num'], errors='coerce')
    df['Text'] = df['Text'].astype(str)
    
    # Drop rows that are fully empty or have missing text
    df.dropna(subset=['Text', 'Surah_Num'], inplace=True)
    df['Surah_Num'] = df['Surah_Num'].astype(int)
    df['Ayah_Num'] = df['Ayah_Num'].astype(int)
    
    # Print high-level diagnostics
    print(f"Dataset Shape: {df.shape[0]} rows (verses), {df.shape[1]} columns")
    print("\n--- Missing Values Check ---")
    print(df.isnull().sum())
    print("\n--- Dataset Structure ---")
    print(df.info())
    print("\n--- Sample Verses ---")
    print(df.head(5))
    
    return df


# ==========================================
# PHASE 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

def perform_eda(df, output_dir="charts"):
    """
    Computes verse lengths, counts, distributions and plots visualizations.
    """
    print("\n=== PHASE 2: EXPLORATORY DATA ANALYSIS ===")
    
    # Create output directory for saving charts if running as script
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # 1. Calculate verse lengths (word count and character count)
    df['Char_Length'] = df['Text'].apply(len)
    df['Word_Length'] = df['Text'].apply(lambda x: len(x.split()))
    
    print("\nSummary Statistics of Verse Lengths:")
    print(df[['Char_Length', 'Word_Length']].describe())
    
    # 2. Plot word and character count distributions
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.histplot(df['Word_Length'], bins=50, kde=True, ax=axes[0], color='#1b4d3e')
    axes[0].set_title('Distribution of Verse Word Counts (Arabic)')
    axes[0].set_xlabel('Word Count per Verse')
    axes[0].set_ylabel('Frequency')
    
    sns.histplot(df['Char_Length'], bins=50, kde=True, ax=axes[1], color='#3a7d44')
    axes[1].set_title('Distribution of Verse Character Counts (Arabic)')
    axes[1].set_xlabel('Character Count per Verse')
    axes[1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'verse_length_distribution.png'), dpi=300)
    print(f"Saved distribution plot to '{output_dir}/verse_length_distribution.png'")
    plt.close()
    
    # 3. Find and visualize Top 10 longest and shortest Surahs by verse count
    surah_counts = df.groupby('Surah_Num').size().reset_index(name='Verse_Count')
    
    # Sorting to get longest and shortest
    longest_surahs = surah_counts.sort_values(by='Verse_Count', ascending=False).head(10)
    shortest_surahs = surah_counts.sort_values(by='Verse_Count', ascending=True).head(10)
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.barplot(x='Surah_Num', y='Verse_Count', data=longest_surahs, ax=axes[0], palette='crest', order=longest_surahs['Surah_Num'])
    axes[0].set_title('Top 10 Longest Chapters (Surahs) by Verse Count')
    axes[0].set_xlabel('Surah Number')
    axes[0].set_ylabel('Number of Verses')
    
    sns.barplot(x='Surah_Num', y='Verse_Count', data=shortest_surahs, ax=axes[1], palette='flare', order=shortest_surahs['Surah_Num'])
    axes[1].set_title('Top 10 Shortest Chapters (Surahs) by Verse Count')
    axes[1].set_xlabel('Surah Number')
    axes[1].set_ylabel('Number of Verses')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top_surahs_comparison.png'), dpi=300)
    print(f"Saved Surah comparison plot to '{output_dir}/top_surahs_comparison.png'")
    plt.close()
    
    # 4. Compare verse lengths of original Arabic with a dummy translation for demonstration
    # (Since we have only original Arabic loaded, we'll simulate a dummy translation of lengths
    # to show the Seaborn comparison plot code).
    print("Simulating/Generating translation text for comparative visualization...")
    df['Dummy_Translation_Word_Length'] = df['Word_Length'].apply(lambda x: int(x * 1.3 + np.random.randint(-2, 5)))
    df['Dummy_Translation_Word_Length'] = df['Dummy_Translation_Word_Length'].clip(lower=1)
    
    plt.figure(figsize=(10, 6))
    comparison_df = pd.melt(df, value_vars=['Word_Length', 'Dummy_Translation_Word_Length'], 
                            var_name='Text_Type', value_name='Word_Count')
    comparison_df['Text_Type'] = comparison_df['Text_Type'].replace({
        'Word_Length': 'Original Arabic',
        'Dummy_Translation_Word_Length': 'English/Translation (Simulated)'
    })
    
    sns.boxplot(x='Text_Type', y='Word_Count', data=comparison_df, palette='Set2')
    plt.title('Comparison of Verse Word Lengths: Arabic vs Translation')
    plt.ylabel('Word Count per Verse')
    plt.xlabel('')
    plt.savefig(os.path.join(output_dir, 'translation_comparison_boxplot.png'), dpi=300)
    print(f"Saved comparative boxplot to '{output_dir}/translation_comparison_boxplot.png'")
    plt.close()
    
    return df


# ==========================================
# PHASE 3: NLP PREPROCESSING PIPELINE
# ==========================================

def clean_arabic_text(text):
    """
    Cleans Arabic text by:
    - Removing Arabic Tashkeel (diacritics: Fatha, Damma, Kasra, Sukun, Shadda, Tanween)
    - Removing punctuation and special characters
    - Normalizing characters (Alef, Yeh, Teh Marbuta)
    - Performing tokenization
    """
    # 1. Define Tashkeel (diacritics) regex pattern
    tashkeel_pattern = re.compile(r'[\u0617-\u061A\u064B-\u0652\u0640]')
    
    # Remove Tashkeel
    text_clean = re.sub(tashkeel_pattern, '', text)
    
    # 2. Normalize letters
    text_clean = re.sub(r'[أإآٱ]', 'ا', text_clean)  # Normalize Alefs
    text_clean = re.sub(r'ى', 'ي', text_clean)       # Normalize Alif Maqsura to Yeh
    text_clean = re.sub(r'ة', 'ه', text_clean)       # Normalize Teh Marbuta to Heh
    
    # 3. Remove punctuation, English/Arabic numbers, and special symbols
    text_clean = re.sub(r'[^\w\s]', '', text_clean)
    text_clean = re.sub(r'\d+', '', text_clean)
    
    # Tokenize
    tokens = text_clean.strip().split()
    
    return " ".join(tokens)


def clean_translation_text(text, language='english'):
    """
    Cleans English or translation text by:
    - Lowercasing the string
    - Removing punctuation and digits
    - Tokenizing
    - Removing stop words
    - Lemmatization (NLTK WordNetLemmatizer)
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation and numbers
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Load stop words
    stop_words = set(stopwords.words(language))
    
    # Filter tokens
    filtered_tokens = [w for w in tokens if w not in stop_words]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(w) for w in filtered_tokens]
    
    return " ".join(lemmatized_tokens)


def preprocess_dataset(df):
    """
    Applies the preprocessing functions to the dataframe.
    """
    print("\n=== PHASE 3: NLP PREPROCESSING ===")
    print("Preprocessing Arabic original text...")
    df['Clean_Arabic'] = df['Text'].apply(clean_arabic_text)
    
    # Let's create a simulated clean translation column for demonstration
    print("Preprocessing Simulated Translation text...")
    df['Simulated_Translation'] = "The praise is for Allah, Lord of the worlds, most gracious, most merciful."
    df['Clean_Translation'] = df['Simulated_Translation'].apply(lambda x: clean_translation_text(x, 'english'))
    
    print("\nSample After Preprocessing:")
    print(df[['Text', 'Clean_Arabic', 'Clean_Translation']].head(3).to_string())
    
    return df


# ==========================================
# PHASE 4: TEXT MINING & FEATURE EXTRACTION
# ==========================================

def extract_features(df, top_n=20):
    """
    Performs N-gram analysis and TF-IDF extraction.
    """
    print("\n=== PHASE 4: TEXT MINING & FEATURE EXTRACTION ===")
    
    # 1. Frequency Analysis for Clean Arabic text (Unigrams and Bigrams)
    # Using TfidfVectorizer with binary count to act as CountVectorizer
    from sklearn.feature_extraction.text import CountVectorizer
    
    vectorizer = CountVectorizer(ngram_range=(1, 2), max_features=1000)
    arabic_counts = vectorizer.fit_transform(df['Clean_Arabic'])
    
    word_freq = pd.Series(
        np.array(arabic_counts.sum(axis=0)).flatten(),
        index=vectorizer.get_feature_names_out()
    ).sort_values(ascending=False)
    
    print(f"\nTop {top_n} Most Frequent Arabic N-grams (Cleaned):")
    print(word_freq.head(top_n))
    
    # Plotting Arabic word frequency
    plt.figure(figsize=(12, 6))
    sns.barplot(x=word_freq.head(top_n).values, y=word_freq.head(top_n).index, palette='viridis')
    plt.title(f'Top {top_n} Most Frequent N-grams in Quran (Arabic - Cleaned)')
    plt.xlabel('Frequency Count')
    plt.ylabel('Term')
    plt.tight_layout()
    plt.savefig('charts/top_arabic_ngrams.png', dpi=300)
    plt.close()
    
    # 2. TF-IDF Vectorizer
    # Group verses by Surah to find unique keyword profiles of chapters
    surah_docs = df.groupby('Surah_Num')['Clean_Arabic'].apply(lambda x: " ".join(x)).reset_index()
    
    tfidf = TfidfVectorizer(max_features=2000)
    tfidf_matrix = tfidf.fit_transform(surah_docs['Clean_Arabic'])
    
    print(f"\nTF-IDF Matrix Shape: {tfidf_matrix.shape[0]} Chapters (Surahs), {tfidf_matrix.shape[1]} unique vocabulary tokens.")
    
    # Print high-TF-IDF terms for a couple of Chapters (e.g. Surah 1 - Al-Fatihah, and Surah 2 - Al-Baqarah)
    feature_names = tfidf.get_feature_names_out()
    for idx, surah_id in enumerate([1, 2]):
        surah_row = surah_docs[surah_docs['Surah_Num'] == surah_id].index[0]
        tfidf_scores = tfidf_matrix[surah_row].toarray().flatten()
        top_terms_idx = tfidf_scores.argsort()[::-1][:5]
        
        print(f"\nTop TF-IDF Terms for Surah {surah_id}:")
        for t_idx in top_terms_idx:
            print(f"  - '{feature_names[t_idx]}': {tfidf_scores[t_idx]:.4f}")
            
    return tfidf, tfidf_matrix


# ==========================================
# PHASE 5: ADVANCED TOPIC MODELING (LDA)
# ==========================================

def run_topic_modeling(df, num_topics=5):
    """
    Applies Latent Dirichlet Allocation (LDA) to extract core themes across Chapters.
    """
    print("\n=== PHASE 5: ADVANCED TOPIC MODELING (LDA) ===")
    
    # Prepare documents (grouping text by Chapter/Surah to identify overarching chapter themes)
    surah_docs = df.groupby('Surah_Num')['Clean_Arabic'].apply(lambda x: " ".join(x)).reset_index()
    
    # TF-IDF Vectorizer or CountVectorizer can be used. For LDA, standard CountVectorizer is usually preferred.
    from sklearn.feature_extraction.text import CountVectorizer
    tf_vectorizer = CountVectorizer(max_df=0.95, min_df=2, max_features=1500)
    tf_matrix = tf_vectorizer.fit_transform(surah_docs['Clean_Arabic'])
    
    # Instantiate LDA model
    lda = LatentDirichletAllocation(
        n_components=num_topics, 
        max_iter=15, 
        learning_method='online', 
        random_state=42
    )
    
    lda.fit(tf_matrix)
    
    # Print the topics and their top words
    tf_feature_names = tf_vectorizer.get_feature_names_out()
    print(f"\nExtracted {num_topics} Topics from Arabic Quran Corpus (by Chapters):")
    
    for topic_idx, topic in enumerate(lda.components_):
        top_words = [tf_feature_names[i] for i in topic.argsort()[:-11:-1]]
        print(f"Topic #{topic_idx + 1}:")
        print(f"  - Words: {', '.join(top_words)}")
        
    return lda, tf_vectorizer


# ==========================================
# MAIN EXECUTION PIPELINE
# ==========================================

if __name__ == "__main__":
    # Path to dataset (from the list_dir output discovered in workspace)
    dataset_path = r"c:\Users\mesum\Documents\project_01\Job Posting.csv~1\Arabic-Original.csv\Arabic-Original.csv"
    
    try:
        # Phase 1: Load and Inspect
        df = load_and_inspect_data(dataset_path)
        
        # Phase 2: Exploratory Data Analysis
        df = perform_eda(df)
        
        # Phase 3: Text Preprocessing
        df = preprocess_dataset(df)
        
        # Phase 4: Feature Extraction (TF-IDF & N-grams)
        tfidf_model, tfidf_matrix = extract_features(df)
        
        # Phase 5: Topic Modeling
        lda_model, vectorizer = run_topic_modeling(df)
        
        print("\n=======================================================")
        print("Pipeline Execution Completed Successfully!")
        print("Visualizations have been saved to the 'charts/' folder.")
        print("=======================================================")
        
    except FileNotFoundError as e:
        print(f"\n[Error] Could not execute pipeline: {e}")
        print("Please ensure the CSV dataset is located at the specified absolute path.")
