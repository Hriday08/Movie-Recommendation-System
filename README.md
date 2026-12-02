# 🎬 AI-Based Movie Recommendation System

A full-stack movie recommendation system that helps users discover movies based on content similarity and user ratings. Built using Python, Scikit-learn, FastAPI, and React, the system combines movie metadata and rating information to generate relevant recommendations.

## ✨ Features

- **Movie Search:** Search and select movies to explore recommendations.
- **Content-Based Recommendations:** Uses TF-IDF vectorization and cosine similarity to find movies with similar content.
- **Collaborative Filtering:** Utilizes user-rating patterns to predict movie preferences.
- **Hybrid Recommendation Engine:** Combines content similarity and predicted ratings to improve recommendation relevance.
- **Movie Details:** Displays movie information, ratings, and poster images.
- **Interactive UI:** Provides a dynamic React interface for searching and discovering movies.
- **Personalized Recommendations:** Generates recommendations based on movie preferences and rating information.

## 🧠 Recommendation Approach

The system combines multiple recommendation techniques:

### 1. Content-Based Filtering

Movie metadata such as title, genres, overview, keywords, cast, and director is processed using TF-IDF vectorization.

Cosine similarity is then used to measure similarity between movies and recommend titles with related content.

### 2. Collaborative Filtering

User-movie rating data is used to identify rating patterns and predict how users may rate movies.

This helps recommend movies based on preferences reflected in the rating dataset.

### 3. Hybrid Recommendation

The hybrid model combines content-based similarity and collaborative filtering predictions to generate recommendations.

It considers both movie characteristics and rating-based preferences rather than relying only on genres.

## 🛠️ Tech Stack

### Frontend
- React
- Vite
- CSS

### Backend
- Python
- FastAPI
- Uvicorn

### Machine Learning & Data Processing
- Scikit-learn
- NumPy
- Pandas
- SciPy

### Data
- MovieLens Dataset
- TMDB API for movie metadata and images

## 📊 Dataset

The project uses movie and user-rating data from the MovieLens dataset, enriched with movie metadata from TMDB.

The dataset includes information such as:

- Movie titles
- Genres
- User ratings
- Movie overviews
- Keywords
- Cast and directors
- Release dates
- Runtime
- Movie posters and backdrops

## 🏗️ System Architecture

The application follows a full-stack architecture:

1. The React frontend allows users to search and select movies.
2. The frontend communicates with the FastAPI backend through REST APIs.
3. The backend processes movie data and recommendation requests.
4. The recommendation engine calculates content similarity and rating-based predictions.
5. The hybrid recommendation system combines the results.
6. Recommended movies and their details are returned to the frontend.

## 🚀 Getting Started

### Prerequisites

- Python
- Node.js and npm
- Git

### Clone the Repository

```bash
git clone <your-repository-url>
cd movie-recommendation-system
```

### Backend Setup

```bash
cd backend
python -m venv venv
```

Activate the virtual environment.

**Windows:**

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

### Frontend Setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite in your browser.

## 🎯 Project Objective

The objective of this project is to develop an intelligent movie recommendation system that combines content-based filtering and collaborative filtering to provide relevant movie suggestions and improve the movie discovery experience.

## 🔮 Future Enhancements

- Improve personalization using additional user interaction data.
- Expand movie metadata and rating coverage.
- Enhance recommendation explanations.
- Optimize recommendation performance for larger datasets.
- Introduce additional recommendation techniques.

## 📌 Conclusion

This project demonstrates the application of machine learning, data processing, and full-stack development to build an interactive recommendation system. By combining movie content similarity with user-rating patterns, it provides a more comprehensive approach to movie discovery.
