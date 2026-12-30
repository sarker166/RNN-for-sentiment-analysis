# IMDb Movie Review Sentiment Analysis

In this project, I trained a Recurrent Neural Network (RNN) to read an IMDb movie review and predict whether it's positive or negative.

## Dataset

I used the [IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) from Kaggle. It has 50,000 reviews with two columns, `review` and `sentiment`.

The file is too large to include here, so you'll need to download it from Kaggle.

## How it works

Raw reviews are messy, so I cleaned them first. I removed HTML tags,urls, punctuations, tokenized the text, dropped stopwords and applied stemming.

I then converted the cleaned text into numbers using TF-IDF and fed it into an RNN built with PyTorch.

## Results

The model reached **85.68% accuracy** on the evaluation data.

## Built with

Python, PyTorch, Pandas, NumPy, NLTK, Regex, Scikit-learn


## Running it yourself

1. Clone the repository.
2. Download `IMDB Dataset.csv` from the Kaggle link above and put it in the project folder.
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Open the notebook and run the cells.
