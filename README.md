# Centralized Product Review Extraction and Feature Analysis for Enhanced Consumer Decision-Making

**MCA Major Project** | Amity University Online | AI and Machine Learning Specialization

**GitHub Repository**: [https://github.com/Kajaldubey25/Centralized-Product-Review-Extraction-and-Feature-Analysis-for-Enhanced-Consumer-Decision-Making.git](https://github.com/Kajaldubey25/Centralized-Product-Review-Extraction-and-Feature-Analysis-for-Enhanced-Consumer-Decision-Making.git)

---

## 📋 Overview

This is a sophisticated web-based recommendation system that leverages **sentiment analysis** and **collaborative filtering** to provide personalized product recommendations. The system implements a simplified version of the **BA-CNN (BERT + Aspect-Focused CNN)** hybrid model for analyzing customer reviews and extracting valuable product insights.

The application analyzes centralized product reviews, extracts meaningful features, and generates ranked product recommendations based on positive sentiment from review text. It combines natural language processing, machine learning, and web technologies to help consumers make informed purchasing decisions.

---

## ✨ Key Features

- **Personalized Product Recommendations**: Generates top 5 product recommendations for valid users based on collaborative filtering
- **Sentiment Analysis**: Analyzes customer reviews using a trained ML model to assess product quality
- **Category Filtering**: Filter recommendations by product categories
- **Interactive Dashboard**: User-friendly web interface for accessing recommendations
- **Real-time Analytics**: Track popular categories, recent searches, and recommendation statistics
- **REST API Endpoints**: Programmatic access to recommendation data
- **Text Preprocessing**: Advanced NLP pipeline including tokenization, lemmatization, and stemming
- **Feature Extraction**: Automatically extracts key product features from review text

---

## 🛠️ Technology Stack

### Backend
- **Python 3.10+**: Core programming language
- **Flask**: Lightweight web framework
- **scikit-learn**: Machine learning models and preprocessing
- **pandas**: Data manipulation and analysis
- **NLTK**: Natural language processing toolkit
- **spaCy**: Advanced NLP pipeline

### Frontend
- **HTML5**: Page structure and markup
- **CSS3**: Styling and responsive design
- **JavaScript**: Client-side interactivity

### Data & Models
- **Pickle**: Serialized trained models and vectorizers
- **TF-IDF Vectorizer**: Text feature extraction
- **Count Vectorizer**: Bag-of-words representation
- **Pre-trained Classification Model**: Sentiment prediction

### Additional Libraries
- **Plotly**: Interactive visualizations
- **Seaborn & Matplotlib**: Statistical data visualization
- **Beautiful Soup**: Web scraping capabilities
- **WordCloud**: Visual representation of text data
- **joblib**: Parallel computing and model persistence

---

## 📊 Screenshots

### Product Recommendation Dashboard
![Product Recommendation Dashboard](Screenshots/Product%20Recommendation%20Dashboard.png)

### Top Recommended Products Dashboard
![Top Recommended Products Dashboard](Screenshots/Top%20Recommended%20Products%20Dashboard.png)

### Product Filter & Recommendation Interface
![Product Filter & Recommendation Interface](Screenshots/Product%20Filter%20%26%20Recommendation%20Interface.png)

### Product Sentiment Evaluation Interface
![Product Sentiment Evaluation Interface](Screenshots/Product%20Sentiment%20Evaluation%20Interface.png)

### System Interface - Additional View
![System Interface](Screenshots/Screenshot%202026-05-20%20at%208.27.01%20PM.png)

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.10 or 3.11**: Download from [python.org](https://www.python.org/downloads/)
- **pip**: Python package manager (included with Python)
- **Virtual Environment** (recommended)

### Installation & Setup

#### macOS

1. **Navigate to the project directory:**
   ```bash
   cd path/to/Major\ Project_Centralized\ Product\ Review
   ```

2. **Create a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```bash
   python -c "import flask, pandas, sklearn, spacy, nltk; print('OK')"
   ```

5. **Start the application:**
   ```bash
   python app.py
   ```

6. **Access the web interface:**
   - Open your browser and navigate to: **http://127.0.0.1:5000**
   - If port 5000 is busy, use port 5001:
     ```bash
     python -c "from app import app; app.run(host='127.0.0.1', port=5001)"
     ```

7. **Stop the server:**
   - Press **Ctrl+C** in the terminal

#### Windows

1. **Navigate to the project directory:**
   ```cmd
   cd path\to\Major Project_Centralized Product Review
   ```

2. **Create a virtual environment:**
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```

3. **Install dependencies:**
   ```cmd
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```cmd
   python -c "import flask, pandas, sklearn, spacy, nltk; print('OK')"
   ```

5. **Start the application:**
   ```cmd
   python app.py
   ```

6. **Access the web interface:**
   - Open your browser and navigate to: **http://127.0.0.1:5000**
   - If port 5000 is busy, use port 5001

7. **Stop the server:**
   - Press **Ctrl+C** in the terminal

---

## 💻 Usage

### Web Interface

1. **Enter a Valid User ID**: Select from the predefined list of valid users:
   - `00sab00`, `1234`, `zippy`, `zburt5`, `joshua`, `dorothy w`, `rebecca`, `walker557`, `samantha`, `raeanne`, `kimmie`, `cassie`, `moore222`

2. **Select Category (Optional)**: Filter recommendations by product category

3. **Get Recommendations**: Click the recommendation button to view:
   - Top 5 products ranked by sentiment score
   - Average sentiment score across recommendations
   - Average predicted rating
   - Product details and attributes

4. **View Analytics**: Monitor:
   - Total recommendations generated
   - Popular categories accessed
   - Recent search history
   - Last update timestamp

---

## 📁 Project Structure

```
Major Project_Centralized Product Review/
├── Major Project-Code/
│   ├── app.py                          # Flask web application
│   ├── model.py                        # ML model and recommendation logic
│   ├── requirements.txt                # Python dependencies
│   ├── USER_GUIDE.md                   # Detailed user guide
│   ├── analysis.ipynb                  # Jupyter notebook for analysis & retraining
│   ├── data/
│   │   ├── sample30.csv                # Product review dataset
│   │   └── Data+Attribute+Description.csv
│   ├── pickle_files/                   # Serialized pre-trained models
│   │   ├── count_vector.pkl
│   │   ├── tfidf_transformer.pkl
│   │   ├── model.pkl
│   │   └── user_final_rating.pkl
│   ├── checkpoints/                    # Model checkpoints
│   ├── templates/
│   │   └── index.html                  # Web UI template
│   └── Kajal_Centralized Product Review.pdf
├── Screenshots/                        # Project screenshots
│   ├── Product Recommendation Dashboard.png
│   ├── Top Recommended Products Dashboard.png
│   ├── Product Filter & Recommendation Interface.png
│   ├── Product Sentiment Evaluation Interface.png
│   └── Screenshot 2026-05-20 at 8.27.01 PM.png
└── README.md                           # This file
```

---

## 📊 Dataset & Models

### Dataset
- **sample30.csv**: Contains 30 products with review data
- **Attributes**: Product ID, reviews, ratings, categories, and more
- **Size**: Representative sample of product review data

### Trained Models
The `pickle_files/` directory contains pre-trained models:

- **count_vector.pkl**: CountVectorizer for text tokenization
- **tfidf_transformer.pkl**: TF-IDF transformer for feature weighting
- **model.pkl**: Trained sentiment classification model
- **user_final_rating.pkl**: User-item rating matrix for collaborative filtering

### Sentiment Analysis Pipeline
1. **Text Preprocessing**: Remove special characters, lowercase, tokenize
2. **Normalization**: Remove stopwords, apply stemming and lemmatization
3. **Feature Extraction**: Convert text to TF-IDF vectors
4. **Classification**: Predict sentiment using trained ML model
5. **Ranking**: Sort products by sentiment score

---

## 🔬 Core Components

### app.py
Flask web application handling:
- Route management (`/`, `/recommend`)
- User session management
- Analytics tracking
- Template rendering

### model.py
Machine learning logic including:
- Text preprocessing and normalization
- Sentiment prediction
- Product feature extraction
- Collaborative filtering for recommendations
- Category filtering

### analysis.ipynb
Jupyter notebook for:
- Exploratory data analysis
- Model training and evaluation
- Performance metrics
- Data visualization

---

## 📋 Valid User IDs

The application includes a predefined list of valid user IDs from the dataset:
```
00sab00, 1234, zippy, zburt5, joshua, dorothy w, rebecca, walker557, 
samantha, raeanne, kimmie, cassie, moore222
```

---

## 🔧 System Requirements

| Requirement | Details |
|-------------|---------|
| **Operating System** | macOS, Windows, or Linux |
| **Python Version** | 3.10 or 3.11 |
| **RAM** | Minimum 4 GB (8 GB recommended) |
| **Disk Space** | ~500 MB for dependencies |
| **Internet** | Required for initial setup and spaCy model download |

---

## 📚 Dependencies

All required packages are listed in `requirements.txt`:
- Flask >= 2.2.3
- pandas >= 2.1.1
- scikit-learn >= 1.3.1
- NLTK >= 3.8.1
- spaCy >= 3.7.2
- NumPy >= 1.26.0
- Plotly >= 5.17.0
- Beautiful Soup 4 >= 4.12.2
- And more (see `requirements.txt`)

---

## 🎓 Academic Background

**Student**: Kajal Kumari  
**University**: Amity University Online  
**Program**: Master of Computer Applications (MCA)  
**Specialization**: AI and Machine Learning  
**Project Type**: Major Research Implementation  

This project implements concepts from advanced NLP, machine learning, and collaborative filtering as part of the MCA curriculum.

---

## 📝 Documentation

- **USER_GUIDE.md**: Comprehensive setup and usage instructions
- **Jupyter Notebook** (analysis.ipynb): Detailed analysis and model training code
- **Project PDF**: Academic documentation of the research implementation

---

## ⚙️ Troubleshooting

### Port 5000 Already in Use
If you see "Address already in use" error:
```bash
python -c "from app import app; app.run(host='127.0.0.1', port=5001)"
```

### Missing Dependencies
Ensure your virtual environment is activated and run:
```bash
pip install -r requirements.txt
```

### spaCy Model Error
If you encounter spaCy model issues:
```bash
python -m spacy download en_core_web_sm
```

### Module Import Errors
Verify all dependencies are installed:
```bash
python -c "import flask, pandas, sklearn, spacy, nltk; print('OK')"
```

---

## 📧 Contact & Information

For questions or issues regarding this project, refer to:
- **USER_GUIDE.md**: Detailed technical documentation
- **analysis.ipynb**: Code implementation details
- **Kajal_Centralized Product Review.pdf**: Academic documentation

---

## 📄 License

This project is developed as an academic submission for Amity University Online's MCA program.

---

**Last Updated**: May 2026  
**Version**: 1.0
