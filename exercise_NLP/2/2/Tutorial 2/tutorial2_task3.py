import re

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from sklearn.model_selection import train_test_split

from tutorial2_task1 import load_glove_model


def generate_mappings(embeddings):
    """
    Generate mappings between words and unique integer IDs based on the provided embeddings.

    This function takes a dictionary of word embeddings and creates two mapping dictionaries:
    - One mapping words to their corresponding integer IDs (word2id).
    - The other mapping integer IDs back to the corresponding words (id2word).

    A special token `<unk>` for unknown words is also added to the mappings with an ID of 0.
    The same ID is used for padding. The words of the embeddings dictionary get IDs 1..N, in the
    order of the dictionary, so that ID i corresponds to row i of the matrix returned by
    `build_embedding_matrix`.

    Parameters:
    embeddings (dict): A dictionary where keys are words (str) and values are their corresponding 
                       embeddings (numpy arrays).

    Returns:
    tuple: A tuple containing three elements:
        - vocabulary (list of str): A list of all words in the embeddings dictionary.
        - word2id (dict): A dictionary mapping words (str) to their unique integer IDs (int).
        - id2word (dict): A dictionary mapping integer IDs (int) to their corresponding words (str).

    Example:
    >>> embeddings = {"the": np.array([1.0, 2.0]), "a": np.array([3.0, 4.0])}
    >>> vocabulary, word2id, id2word = generate_mappings(embeddings)
    >>> print(vocabulary) # Prints ['<unk>', 'the', 'a']
    >>> print(word2id)   # Prints {'<unk>': 0, 'the': 1, 'a': 2}
    >>> print(id2word)   # Prints {0: '<unk>', 1: 'the', 2: 'a'}
    """
    vocabulary = ["<unk>"] + list(embeddings.keys())

    word2id = {token: index for index, token in enumerate(vocabulary)}
    id2word = {index: token for index, token in enumerate(vocabulary)}

    return vocabulary, word2id, id2word


def build_embedding_matrix(embeddings, vocabulary):
    """
    Build the pre-trained embedding matrix that matches the IDs from `generate_mappings`.

    Row i of the returned matrix is the GloVe vector of `vocabulary[i]`. Row 0 (`<unk>` / padding)
    is a zero vector.

    Parameters:
    embeddings (dict): A dictionary mapping words (str) to their GloVe vectors (numpy arrays).
    vocabulary (list of str): The vocabulary returned by `generate_mappings`.

    Returns:
    torch.Tensor: A float tensor of shape (len(vocabulary), embedding_dim).

    Example:
    >>> embeddings = {"the": np.array([1.0, 2.0]), "a": np.array([3.0, 4.0])}
    >>> vocabulary, word2id, id2word = generate_mappings(embeddings)
    >>> build_embedding_matrix(embeddings, vocabulary)
    tensor([[0., 0.],
            [1., 2.],
            [3., 4.]])
    """
    embedding_dim = len(next(iter(embeddings.values())))
    matrix = np.zeros((len(vocabulary), embedding_dim), dtype=np.float32)

    for index, token in enumerate(vocabulary[1:], start=1):
        matrix[index] = embeddings[token]

    return torch.from_numpy(matrix)


def tokenize(raw_text):
    """
    Tokenize a given string into individual words.

    This function preprocesses the raw text by replacing contractions of the form "n't" with " not" 
    to standardize them. It then tokenizes the modified text into individual words. The tokenization 
    is case-insensitive as the text is converted to lowercase before tokenizing.

    Parameters:
    raw_text (str): The raw text string that needs to be tokenized.

    Returns:
    list: A list of word tokens extracted from the input text.

    Note:
    The function uses regular expressions for tokenization, thus it captures words formed of alphanumeric 
    characters and ignores punctuation.

    Example:
    >>> text = "I can't believe it's not butter!"
    >>> tokenize(text)
    ['i', 'ca', 'not', 'believe', 'it', 's', 'not', 'butter']
    """
    raise NotImplementedError()  # TODO: Complete the function


def load_training_data(fname):
    """
    Load training data for sentiment analysis from a specified file.

    This function opens a file, reads its content line by line, and tokenizes each line. 
    It assumes that the file contains text data where each line represents a different review. 
    The function also creates a target tensor for sentiment labels, assigning 1 for positive 
    sentiment (which are assumed to be on the odd lines of the file) and 0 for negative sentiment 
    (on the even lines).

    Parameters:
    fname (str): The filename of the text file to be read.

    Returns:
    tuple: A tuple containing two elements:
        - words (list of list of str): A list where each element is a list of tokens 
          from each line of the file.
        - targets (torch.Tensor): A 1D tensor of the same length as `words`, containing 
          sentiment labels (1 for positive, 0 for negative).

    Example:
    >>> words, targets = load_training_data("reviews.txt")
    >>> print(words[0]) # Prints the tokens of the first line in the file
    >>> print(targets[0]) # Prints the sentiment label of the first line
    """
    # TODO: Complete the function
    words =[]
    targets =[]
    with open(fname,'r',encoding="utf-8") as f:
        for index, line in enumerate(f):
            tokens = line.strip().split()
            words.append(tokens)
            targets.append(1 if index%2==0 else 0)

    targets_tensor = torch.tensor(targets, dtype=torch.long)

    return words, targets_tensor


def encode_and_pad(words, word2id, max_size):
    """
    Encode and pad a list of sentences to a specified maximum size.

    This function takes a list of sentences, where each sentence is a list of words. 
    It encodes each word into its corresponding integer ID using the provided `word2id` mapping. 
    If a word is not found in the mapping, it defaults to 0 (usually representing an unknown word). 
    Each sentence is then padded with zeros to ensure that all encoded sentences have the same length, 
    specified by `max_size`.

    If a sentence is longer than `max_size`, it is truncated to fit.

    Parameters:
    words (list of list of str): A list of sentences, each sentence being a list of words.
    word2id (dict): A dictionary mapping words (str) to their unique integer IDs (int).
    max_size (int): The maximum size to which each sentence will be padded or truncated.

    Returns:
    list: A list of 1D tensors, each tensor representing an encoded and padded sentence.

    Example:
    >>> words = [["hello", "world"], ["this", "is", "a", "test"]]
    >>> word2id = {"hello": 1, "world": 2, "this": 3, "is": 4, "a": 5, "test": 6}
    >>> max_size = 5
    >>> encoded_padded_sentences = encode_and_pad(words, word2id, max_size)
    >>> print(encoded_padded_sentences)
    [tensor([1, 2, 0, 0, 0]), tensor([3, 4, 5, 6, 0])]
    """
    features = [
        torch.tensor([word2id.get(token, 0) for token in line]) for line in words
    ]
    
    features_padded = []
    
    for feature in features:
        if len(feature) > max_size:
            features_padded.append(
                feature[:max_size]
            )
        else:
            features_padded.append(
                F.pad(feature, (0, max_size - len(feature)))
            )

    return features_padded


def train(inputs, targets, num_epochs, embeddings):
    """
    Train a sentiment classifier using given inputs and targets.

    This function initializes a SentimentClassifier with the specified vocabulary size and 
    embedding dimension. It uses the Adam optimizer and binary cross-entropy loss for training. 
    The function iterates over the specified number of epochs, training the classifier with the 
    provided inputs and targets. The loss is calculated for each input-target pair, and the 
    parameters of the classifier are updated accordingly. The function also prints the loss at 
    each epoch and accumulates the total loss over all epochs.

    `embeddings` is the pre-trained embedding matrix from `build_embedding_matrix`. Its rows must
    line up with the word IDs used in `inputs`. The classifier's embedding layer is initialised
    with these GloVe vectors.
    """
    vocab_size, embedding_dim = embeddings.shape

    clf = SentimentClassifier(vocab_size, embedding_dim, pretrained_embeddings=embeddings)
    optimizer = optim.Adam(clf.parameters(), lr=0.001)
    loss_function = nn.BCELoss()
    losses = []
    accuracy =[]
    
    # TODO: complete the code
    for epoch in range(num_epochs):
        total_loss =0.0
        correct_sum=0
        pre_sum=0

        for input, target in zip(inputs,targets):

            optimizer.zero_grad()

            output = clf(input.unsqueeze(0))  #the prob was calculated in forward propagation. We don't need to calculate again right here

            loss = loss_function(output,target.float().view_as(output))

            loss.backward()

            optimizer.step()

            total_loss+=loss.item()

            pred = 1 if output.item() >= 0.5 else 0
            label = int(target.item())
            if pred == label:
                correct_sum += 1
            pre_sum += 1
            
        losses.append(total_loss)
        accuracy.append(correct_sum/pre_sum)
    
    return losses,accuracy,clf


class SentimentClassifier(nn.Module):
    """
    A sentiment classifier based on a Long Short-Term Memory (LSTM) network.

    If `pretrained_embeddings` (a tensor of shape (input_size, embedding_dim)) is given, the
    embedding layer is initialised with it, e.g. with GloVe vectors. With `freeze_embeddings=True`
    these vectors stay fixed during training.
    """

    def __init__(self, input_size, embedding_dim, hidden_dim=256, LSTM_layers_size=2,
                 pretrained_embeddings=None, freeze_embeddings=True):
        super(SentimentClassifier, self).__init__()

        self.hidden_dim = hidden_dim

        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings, freeze=freeze_embeddings, padding_idx=0
            )
        else:
            self.embedding = nn.Embedding(input_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim, hidden_size=hidden_dim, num_layers=LSTM_layers_size, batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, 1)
        self.sig = nn.Sigmoid()

    def forward(self, input):
        output = None
        
        # TODO: Complete the function
        #(batch_size, sentence_lenth, embedding_dim)
        embed = self.embedding(input)

        #let model read the whole sentence in order and accumulate information of words gradually (lstm_layer_size, batch_size, hidden_dim)
        _, (h_n, c_n) = self.lstm(embed)
        last_hidden = h_n[-1]   #we just need final state which indicates overall summary  (batch_size, hidden_dim)

        #transform vector with overall summary to score which indates sentiment (batch_size,1)
        logits = self.fc(last_hidden)

        #reduce score to sig probs(0-1) and reduce to 1 dim list to correspond to targets
        output = self.sig(logits).squeeze(-1)

        return output
