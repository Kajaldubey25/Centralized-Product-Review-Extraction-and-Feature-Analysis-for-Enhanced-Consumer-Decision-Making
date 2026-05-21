# Import required libraries and modules
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import model
import json
import pandas as pd
from datetime import datetime

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'NTCC_2025_BA_CNN_Secret_Key'  # For session management

# Predefined list of valid user IDs
valid_userid = [
    '00sab00', '1234', 'zippy', 'zburt5', 'joshua', 'dorothy w',
    'rebecca', 'walker557', 'samantha', 'raeanne', 'kimmie',
    'cassie', 'moore222'
]

# Analytics data store
analytics = {
    "searches": [],
    "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "popular_categories": {},
    "total_recommendations": 0
}

# Route for the home page
@app.route('/')
def view():
    # Get all available categories for filtering
    try:
        # Get product recommendations for a sample user to extract categories
        sample_recommendations = model.recommend_products('joshua')
        categories = model.get_available_categories(sample_recommendations)
    except Exception as e:
        print(f"Error fetching categories: {e}")
        categories = []
    
    return render_template('index.html', 
                          categories=categories,
                          analytics=analytics,
                          last_update=analytics["last_updated"])

# Route to handle product recommendations
@app.route('/recommend', methods=['POST'])
def recommend_top5():
    user_name = request.form.get('User Name', '')
    selected_category = request.form.get('category', None)
    
    # Store user name in session for persistence
    if user_name:
        session['user_name'] = user_name

    # For analytics
    if selected_category:
        if selected_category in analytics["popular_categories"]:
            analytics["popular_categories"][selected_category] += 1
        else:
            analytics["popular_categories"][selected_category] = 1
    
    analytics["total_recommendations"] += 1
    analytics["searches"].append({
        "user": user_name,
        "category": selected_category,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    
    # Keep only the last 10 searches in analytics
    if len(analytics["searches"]) > 10:
        analytics["searches"] = analytics["searches"][-10:]
    
    analytics["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # If user is valid, generate and display top 5 recommendations
    if user_name in valid_userid and request.method == 'POST':
        try:
            # Get all product recommendations
            top20_products = model.recommend_products(user_name)
            
            # Get available categories for the filter dropdown
            categories = model.get_available_categories(top20_products)
            
            # Apply category filter and get top 5 products
            get_top5 = model.top5_products(top20_products, selected_category)
            
            # Calculate the average sentiment score
            avg_sentiment = round(get_top5['sentiment_score'].mean(), 1) if 'sentiment_score' in get_top5.columns else 0
            
            # Calculate the average predicted rating
            avg_rating = round(get_top5['predicted_rating'].mean(), 1) if 'predicted_rating' in get_top5.columns else 0
            
            return render_template(
                'index.html',
                column_names=get_top5.columns.values,
                row_data=list(get_top5.values.tolist()),
                zip=zip,
                categories=categories,
                selected_category=selected_category,
                user_name=user_name,
                avg_sentiment=avg_sentiment,
                avg_rating=avg_rating,
                analytics=analytics,
                last_update=analytics["last_updated"],
                text='Top products with positive sentiment features identified through BA-CNN hybrid analysis'
            )
        except Exception as e:
            print(f"Error in recommendation: {e}")
            return render_template('index.html', 
                                  text=f'An error occurred while processing your request. Technical details: {str(e)}',
                                  categories=[],
                                  analytics=analytics,
                                  last_update=analytics["last_updated"])
    # Handle invalid user input
    elif user_name not in valid_userid:
        return render_template('index.html', 
                              text='No user data available in our federated learning network. Please try one of the sample user IDs.',
                              categories=[],
                              analytics=analytics,
                              last_update=analytics["last_updated"])
    else:
        return render_template('index.html',
                               analytics=analytics,
                               last_update=analytics["last_updated"])

# API endpoint for product recommendations (for AJAX calls)
@app.route('/api/recommend/<user_name>', methods=['GET'])
def api_recommend(user_name):
    if user_name in valid_userid:
        selected_category = request.args.get('category', None)
        try:
            top20_products = model.recommend_products(user_name)
            get_top5 = model.top5_products(top20_products, selected_category)
            # Convert DataFrame to dict for JSON response
            result = get_top5.to_dict(orient='records')
            return jsonify({'success': True, 'products': result})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})
    else:
        return jsonify({'success': False, 'error': 'Invalid user ID'})

# API endpoint for analytics data
@app.route('/api/analytics', methods=['GET'])
def api_analytics():
    return jsonify({
        'total_recommendations': analytics["total_recommendations"],
        'popular_categories': analytics["popular_categories"],
        'last_updated': analytics["last_updated"]
    })

# Run the app
if __name__ == '__main__':
    app.debug = False
    app.run()
