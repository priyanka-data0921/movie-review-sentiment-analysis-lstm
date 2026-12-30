# Movie Review Sentiment Analysis Using LSTM

## Project overview

Online entertainment platforms receive large volumes of audience feedback. Manually reading and categorizing every review can be time-consuming, making it difficult to understand audience reactions at scale.

This project demonstrates a natural language processing (NLP) solution that classifies IMDb movie reviews as **positive** or **negative** using a Long Short-Term Memory (LSTM) neural network.

The goal is to show how unstructured text feedback can be transformed into a format that a machine-learning model can analyze and classify.

## Business problem

A streaming service, movie studio, or entertainment platform may receive thousands of reviews after a movie release. Teams need a practical way to understand the overall direction of audience sentiment without manually reviewing every comment.

An automated sentiment classifier can help:
- summarize large volumes of audience feedback;
- monitor reactions to movies, shows, or new releases;
- identify changes in positive and negative sentiment over time;
- prioritize reviews for further investigation by customer experience or content teams.

The model is intended as a decision-support tool. It does not replace human interpretation of nuanced feedback.

## Dataset

The project uses the IMDb movie review dataset available through TensorFlow/Keras.

| Dataset detail | Description |
|---|---|
| Total reviews | 50,000 |
| Training reviews | 25,000 |
| Test reviews | 25,000 |
| Classification | Binary: positive or negative |
| Vocabulary limit | 10,000 most frequent words |
| Review sequence length | 200 tokens after padding/truncation |

Each review is represented as a sequence of integer word IDs. The labels indicate positive or negative sentiment.

## Why LSTM?

Movie reviews are sequential text: the order and context of words can change the meaning of a sentence. A Long Short-Term Memory (LSTM) network is a type of recurrent neural network designed to process sequences and retain useful information from earlier tokens.

For example, the sentiment conveyed by a phrase such as "the story was not good" depends on the relationship between the words, not simply on the presence of the word "good."

LSTM is therefore a reasonable baseline architecture for this sequence-classification problem.

## Solution approach

1. **Load the data** – retrieve the IMDb training and test datasets.
2. **Limit the vocabulary** – keep the 10,000 most frequent word IDs.
3. **Prepare sequences** – pad or truncate reviews to a consistent length of 200 tokens.
4. **Create embeddings** – learn a 64-dimensional representation for each word ID.
5. **Learn sequence patterns** – pass the embedded review through an LSTM layer with 64 units.
6. **Classify sentiment** – use a dense layer and sigmoid output to estimate positive sentiment probability.
7. **Evaluate** – measure performance on the held-out test set.

## Model architecture

| Layer | Configuration | Purpose |
|---|---|---|
| Input | 200 tokens | Receives a fixed-length review sequence |
| Embedding | 10,000 vocabulary size, 64 dimensions | Converts token IDs into learned vectors |
| LSTM | 64 units | Learns sequential patterns and context |
| Dense | 32 units, ReLU | Learns a classification representation |
| Output | 1 unit, sigmoid | Produces positive sentiment probability |

### Training configuration

- Optimizer: Adam
- Loss function: Binary cross-entropy
- Evaluation metric: Accuracy
- Epochs: 5
- Batch size: 64
- Validation split: 20% of the training data

## Results

The recorded model evaluation on the held-out test dataset is:

| Metric | Result |
|---|---:|
| Test accuracy | **71.12%** |
| Test loss | **0.6089** |

These values reflect the recorded run in the notebook. They represent a baseline result, not a production-ready performance claim. The training and validation plots in the notebook can be used to inspect how the model learned across epochs.

## Business value

A sentiment classification workflow like this can help teams:
- get an initial view of audience sentiment at scale;
- monitor reactions after content launches;
- spot potential changes in customer feedback trends;
- direct human attention toward reviews that need closer analysis.

For a real deployment, predictions should be aggregated and reviewed alongside other customer feedback signals.

## Limitations

- The model classifies sentiment only as positive or negative.
- It does not explain the reasons behind a review.
- Sarcasm, irony, mixed opinions, and subtle language can be difficult to classify.
- The result depends on the dataset and training configuration.
- The current model is a learning baseline and would need further validation before business use.

## Potential improvements

- Tune vocabulary size and maximum review length.
- Experiment with embedding dimensions and LSTM units.
- Add dropout or recurrent dropout to help manage overfitting.
- Evaluate precision, recall, F1-score, and a confusion matrix.
- Test on reviews from a different source to assess generalization.
- Compare the LSTM baseline with GRU and Transformer-based approaches.

## Repository contents

- `movie_review_sentiment_analysis_lstm.ipynb` – end-to-end notebook covering data loading, preprocessing, model development, training, evaluation, visualizations, and an example prediction.

## Technologies

Python · TensorFlow · Keras · NumPy · Matplotlib · Natural Language Processing · LSTM

## How to run

1. Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab.
2. Install the required packages if they are not already available:
   `pip install tensorflow numpy matplotlib`
3. Run the notebook cells from top to bottom.
4. The IMDb dataset will be downloaded through the TensorFlow/Keras dataset utility on the first run.
