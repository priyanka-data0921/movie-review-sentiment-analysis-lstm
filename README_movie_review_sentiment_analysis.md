# Movie Review Sentiment Analysis Using LSTM

## Business problem
Entertainment platforms receive large volumes of audience feedback. Reading every review manually makes it difficult to understand customer sentiment quickly and consistently.

This project demonstrates a binary sentiment-classification workflow that predicts whether an IMDb movie review is positive or negative using natural language processing (NLP) and an LSTM neural network.

## Objective
Build a baseline model that classifies movie reviews into two sentiment categories:
- Positive
- Negative

## Dataset
- IMDb movie review dataset from TensorFlow/Keras
- 50,000 reviews total
- 25,000 training reviews and 25,000 test reviews
- Vocabulary limited to the 10,000 most frequent words
- Reviews padded/truncated to 200 tokens

## Why LSTM?
Movie reviews are sequences of words, and word order matters. An LSTM (Long Short-Term Memory) network is designed to process sequences while retaining useful information from earlier parts of the input. This makes it a reasonable baseline architecture for text sentiment classification.

## Approach
1. Load the IMDb dataset.
2. Limit the vocabulary to the 10,000 most frequent words.
3. Pad or truncate each review to 200 tokens.
4. Convert word IDs into learned embeddings.
5. Process each review with an LSTM layer.
6. Use a sigmoid output to predict positive sentiment probability.
7. Evaluate the model on the held-out test dataset.

## Model architecture
- Embedding layer: 64-dimensional word vectors
- LSTM layer: 64 units
- Dense layer: 32 units with ReLU activation
- Output layer: 1 unit with sigmoid activation

Training configuration:
- Optimizer: Adam
- Loss: Binary cross-entropy
- Metric: Accuracy
- Epochs: 5
- Batch size: 64
- Validation split: 20%

## Recorded result
The notebook's recorded evaluation from the existing run:
- **Test accuracy: 71.12%**
- **Test loss: 0.6089**

This is a baseline result and should not be interpreted as production-ready performance. Further tuning and evaluation are needed.

## Business applications
- Summarizing large volumes of audience feedback
- Monitoring audience reactions to movies or streaming releases
- Tracking positive/negative sentiment trends over time
- Helping teams prioritize reviews for deeper analysis

## Limitations
The model predicts only positive or negative sentiment. It does not explain the reasons behind a review, reliably detect sarcasm, or capture every nuance of language. Its predictions should support human analysis rather than replace it.

## Future improvements
- Tune vocabulary size and review sequence length
- Experiment with embedding dimensions and LSTM units
- Add dropout or recurrent dropout
- Evaluate precision, recall, F1-score, and a confusion matrix
- Compare the LSTM baseline with GRU and Transformer models

## Files
- `movie_review_sentiment_analysis_lstm.ipynb` — end-to-end notebook with data preparation, model training, evaluation, visualizations, and a sample prediction.

## Technologies
Python · TensorFlow · Keras · NumPy · Matplotlib · NLP · LSTM
