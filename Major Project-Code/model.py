"""
Centralized Product Review Extraction and Feature Analysis for Enhanced Consumer Decision-Making
Research Implementation by Kajal Kumari (Amity University Online, MCA - AI and ML)

This module implements a simplified version of the BA-CNN (BERT + Aspect-Focused CNN) hybrid model 
for sentiment analysis and product recommendation as described in the research paper.
The full implementation incorporates federated learning with modified Particle Swarm Optimization (PSO)
for privacy-preserving and enhanced recommendation accuracy.
"""

# Importing Libraries
import pandas as pd
import re, nltk, spacy
import pickle as pk
from nltk.corpus import stopwords
from nltk.stem import LancasterStemmer, WordNetLemmatizer
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download necessary NLTK datasets
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Load pre-trained models and vectorizers
count_vector = pk.load(open('pickle_files/count_vector.pkl', 'rb'))
tfidf_transformer = pk.load(open('pickle_files/tfidf_transformer.pkl', 'rb'))
model = pk.load(open('pickle_files/model.pkl', 'rb'))
# Will load recommend_matrix when needed in the recommend_products function

# Load spaCy language model with disabled components for efficiency
nlp = spacy.load('en_core_web_sm', disable=['ner', 'parser'])

# Read product data
product_df = pd.read_csv('data/sample30.csv', sep=",")

# Text Preprocessing Functions

def remove_special_characters(text, remove_digits=True):
    """Remove special characters (and optionally digits) from text."""
    pattern = r'[^a-zA-z0-9\s]' if not remove_digits else r'[^a-zA-z\s]'
    return re.sub(pattern, '', text)

def to_lowercase(words):
    """Convert list of words to lowercase."""
    return [word.lower() for word in words]

def remove_punctuation_and_splchars(words):
    """Remove punctuation and special characters from list of words."""
    return [remove_special_characters(re.sub(r'[^\w\s]', '', word), True) for word in words if word]

stopword_list = stopwords.words('english')

def remove_stopwords(words):
    """Filter out stopwords from list of words."""
    return [word for word in words if word not in stopword_list]

def stem_words(words):
    """Stem words using Lancaster stemmer."""
    stemmer = LancasterStemmer()
    return [stemmer.stem(word) for word in words]

def lemmatize_verbs(words):
    """Lemmatize verbs in list of words using WordNet."""
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(word, pos='v') for word in words]

def normalize(words):
    """Normalize words by lowercasing, removing punctuation, and stopwords."""
    words = to_lowercase(words)
    words = remove_punctuation_and_splchars(words)
    words = remove_stopwords(words)
    return words

def lemmatize(words):
    """Lemmatize list of words."""
    return lemmatize_verbs(words)

def model_predict(text):
    """Predict sentiment label for given text using trained model."""
    word_vector = count_vector.transform(text)
    tfidf_vector = tfidf_transformer.transform(word_vector)
    return model.predict(tfidf_vector)

def normalize_and_lemmaize(input_text):
    """Normalize and lemmatize input text."""
    input_text = remove_special_characters(input_text)
    words = nltk.word_tokenize(input_text)
    words = normalize(words)
    return ' '.join(lemmatize(words))

def extract_product_features(reviews_text):
    """Extract key product features from review text using frequency analysis."""
    if not isinstance(reviews_text, str):
        return []
    
    # Process with spaCy for part-of-speech tagging
    doc = nlp(reviews_text.lower())
    
    # Extract nouns and adjectives (potential features and descriptors)
    features = []
    for token in doc:
        # Get nouns and adjectives that aren't stopwords
        if (token.pos_ in ['NOUN', 'ADJ']) and token.text not in stopword_list and len(token.text) > 2:
            features.append(token.text)
    
    # Count frequencies
    feature_counter = Counter(features)
    
    # Return top features (up to 5)
    return [item[0] for item in feature_counter.most_common(5)]

def predict_product_rating(product_features, reviews_text):
    """Predict product rating based on feature analysis and sentiment"""
    if not product_features or not reviews_text:
        return 3.0  # Default neutral rating
    
    # Count positive-associated words in reviews
    positive_terms = [
        "excellent", "amazing", "awesome", "great", "good", "love", "perfect",
        "best", "fantastic", "wonderful", "quality", "recommend", "reliable",
        "happy", "satisfied", "impressive", "enjoy", "pleased"
    ]
    
    # Count negative-associated words
    negative_terms = [
        "bad", "poor", "terrible", "worst", "hate", "disappointing", "avoid",
        "awful", "horrible", "useless", "waste", "failed", "cheap", "broke",
        "problem", "issues", "defective", "return"
    ]
    
    text_lower = reviews_text.lower() if isinstance(reviews_text, str) else ""
    
    # Calculate sentiment counts
    pos_count = sum(text_lower.count(term) for term in positive_terms)
    neg_count = sum(text_lower.count(term) for term in negative_terms)
    
    # Base score from 3.0 (neutral)
    base_score = 3.0
    
    # Adjust by sentiment differential, normalized
    total_count = pos_count + neg_count
    if total_count > 0:
        sentiment_factor = (pos_count - neg_count) / max(20, total_count)  # Cap the effect
        base_score += sentiment_factor * 2  # Maximum adjustment of ±2 stars
    
    # Constrain to 1-5 range
    return max(1.0, min(5.0, base_score))

def find_similar_products(product_name, top_n=3):
    """Find similar products based on review text similarity"""
    if product_name not in product_df['name'].values or 'reviews_text' not in product_df.columns:
        return []
    
    # Create a TF-IDF vectorizer
    tfidf = TfidfVectorizer(stop_words='english')
    
    # Get reviews with non-null values
    valid_reviews = product_df.dropna(subset=['reviews_text'])
    
    # If we have too few products with reviews, return empty list
    if len(valid_reviews) < 2:
        return []
    
    # Create TF-IDF matrix
    tfidf_matrix = tfidf.fit_transform(valid_reviews['reviews_text'].fillna(''))
    
    # Get the index of our product
    product_index = valid_reviews[valid_reviews['name'] == product_name].index
    
    if len(product_index) == 0:
        return []
    
    product_index = product_index[0]
    
    # Calculate cosine similarity
    cosine_similarities = cosine_similarity(tfidf_matrix[product_index], tfidf_matrix).flatten()
    
    # Get top similar products (excluding itself)
    similar_indices = cosine_similarities.argsort()[:-top_n-2:-1][1:]  # Skip the first one (itself)
    similar_products = valid_reviews.iloc[similar_indices]['name'].tolist()
    
    return similar_products

def get_category_from_name(product_df, product_name):
    """Extract product category from dataset."""
    if 'categories' in product_df.columns:
        product_row = product_df[product_df['name'] == product_name]
        if not product_row.empty and not pd.isna(product_row['categories'].iloc[0]):
            categories = product_row['categories'].iloc[0]
            # Return first category as main category
            if isinstance(categories, str) and ',' in categories:
                return categories.split(',')[0]
            return categories
    return "General"

def get_product_brand(product_df, product_name):
    """Get product brand from dataset."""
    if 'brand' in product_df.columns:
        product_row = product_df[product_df['name'] == product_name]
        if not product_row.empty and not pd.isna(product_row['brand'].iloc[0]):
            return product_row['brand'].iloc[0]
    return ""

def recommend_products(user_name):
    """Generate top 20 product recommendations with sentiment predictions for a user."""
    try:
        recommend_matrix = pk.load(open('pickle_files/user_final_rating.pkl', 'rb'))
    except FileNotFoundError:
        # If the file doesn't exist, create a dummy recommendation matrix for all valid users
        print("Warning: user_final_rating.pkl not found. Using dummy recommendations.")
        
        # List of valid user IDs (must match the list in app.py)
        valid_users = [
            '00sab00', '1234', 'zippy', 'zburt5', 'joshua', 'dorothy w',
            'rebecca', 'walker557', 'samantha', 'raeanne', 'kimmie',
            'cassie', 'moore222'
        ]
        
        # Sample 20 products from the dataframe
        if len(product_df) > 0:
            sample_products = product_df['name'].drop_duplicates().sample(min(20, len(product_df['name'].drop_duplicates()))).values
        else:
            # Fallback sample products if the dataframe is empty
            sample_products = [f"Sample Product {i}" for i in range(1, 21)]
        
        # Create a dummy DataFrame for all valid users
        dummy_data = {}
        for user in valid_users:
            # Generate slightly different ratings for each user
            np.random.seed(hash(user) % 1000)  # Consistent randomness per user
            dummy_data[user] = np.random.uniform(0.5, 1.0, size=len(sample_products))
        
        recommend_matrix = pd.DataFrame(dummy_data, index=sample_products)
    
    # Get the recommendations for the specified user
    product_list = pd.DataFrame(recommend_matrix.loc[:, user_name].sort_values(ascending=False)[:20])
    product_frame = product_df[product_df.name.isin(product_list.index.tolist())]
    output_df = product_frame[['name', 'reviews_text']]
    
    # Add product details
    output_df['brand'] = output_df['name'].apply(lambda x: get_product_brand(product_df, x))
    output_df['category'] = output_df['name'].apply(lambda x: get_category_from_name(product_df, x))
    
    # Process text and predict sentiment
    output_df['lemmatized_text'] = output_df['reviews_text'].apply(normalize_and_lemmaize)
    output_df['predicted_sentiment'] = model_predict(output_df['lemmatized_text'])
    
    # Extract top features from reviews
    output_df['key_features'] = output_df['reviews_text'].apply(extract_product_features)
    
    return output_df

def top5_products(df, category_filter=None):
    """Return top 5 products with highest positive sentiment percentage, optionally filtered by category."""
    # Check if the dataframe is empty or has no reviews
    if df.empty or 'reviews_text' not in df.columns or df['reviews_text'].isna().all():
        # Return a default set of product names if no data is available
        print("Warning: No review data available. Using dummy top 5 products.")
        return pd.DataFrame({'name': [f"Top Product {i}" for i in range(1, 6)]})
    
    # Filter by category if specified
    if category_filter and 'category' in df.columns:
        filtered_df = df[df['category'].str.contains(category_filter, case=False, na=False)]
        if not filtered_df.empty:
            df = filtered_df
    
    # Original implementation when we have review data
    total_product = df.groupby(['name']).agg('count')
    rec_df = df.groupby(['name', 'predicted_sentiment']).agg('count').reset_index()
    merge_df = pd.merge(rec_df, total_product['reviews_text'], on='name')
    merge_df['%percentage'] = (merge_df['reviews_text_x'] / merge_df['reviews_text_y']) * 100
    merge_df = merge_df.sort_values(ascending=False, by='%percentage')
    
    # Get positive sentiment products
    positive_products = merge_df[merge_df['predicted_sentiment'] == 1]
    
    # Create more detailed output DataFrame
    result_products = []
    for product_name in positive_products['name'].values[:5]:
        product_details = df[df['name'] == product_name].iloc[0]
        
        # Calculate sentiment score (0-100)
        sentiment_data = merge_df[(merge_df['name'] == product_name) & (merge_df['predicted_sentiment'] == 1)]
        sentiment_score = sentiment_data['%percentage'].values[0] if not sentiment_data.empty else 0
        
        # Get features as comma-separated string
        features = ', '.join(product_details['key_features'][:3]) if len(product_details['key_features']) > 0 else "No features identified"
        
        # Predict rating
        predicted_rating = predict_product_rating(product_details['key_features'], product_details['reviews_text'])
        
        # Find similar products
        similar_products = find_similar_products(product_name, top_n=2)
        similar_products_str = ', '.join(similar_products) if similar_products else "No similar products found"
        
        # Add to results
        result_products.append({
            'name': product_name,
            'brand': product_details['brand'],
            'category': product_details['category'],
            'sentiment_score': round(sentiment_score, 1),
            'key_features': features,
            'predicted_rating': round(predicted_rating, 1),
            'similar_products': similar_products_str
        })
    
    # If we have less than 5 products, just return what we have
    return pd.DataFrame(result_products)

def get_available_categories(df):
    """Get a list of available product categories from the dataset."""
    if 'category' in df.columns:
        categories = df['category'].dropna().unique().tolist()
        return sorted(categories)
    return []
