1. Central Claim

The paper starts introducing by how NLP systems are being trained using simple systems. The authors gave example of the N-gram model (in which the words are grouped in combinations, -> namely unigram,bigram and so on).

Previously proposed architectures had few limits
1. Dataset having few hundred million of words
2. Dimensionality of the word vectors was between 50-100

This paper claims that the simple log-linear architectures (Continuos Bag-of-Words model and Skip-gram model) can learn high quality word embeddings more efficiently than previous NNLMs(Neural network language models), while achieving equal or better performance on semantic and syntactic word relationship tasks.

Main observation -> Complexity arised due to non-linear hidden layers in the model
This increased the computational cost for large datasets. Authors mention the use of NNLMs and RNNLMs(recursive neural network language models) which produced exceptionally precise embeddings but were computionally expensive due to hidden layers as discussed.

So the authors claim that these simple log-linear architectures can eliminate the need of non-linear hidden layers and these models can be trained on much larger datasets with higher dimensional embeddings.

2. Core architecture/ Algorithm to implement

Continuos Bag-of-words(CBOW):

Similar to feedforward NNLM , Non-linear hidden layer is removed
A common projection layer for all the words.
In the projection layer its averages(or sums) the embeddings of context words.

Algorithm ->
1. Context Window: The model looks at a set number of words before and after a specific target word. For example, with a window size of 2, the words \(w_{t-2}, w_{t-1}, w_{t+1}, w_{t+2}\) are used as input to predict the target word \(w_{t}\).

2. One-hot encoding: The context words are converted into one hot encoded vectors.

3. Projection-layer a.k.a. projection: These one hot encoded vectors are mapped to continuos embeddings and averaged(or summed) into a single context vector

4. Prediction: The model then passes this single context vector through a shallow neural network to predict the most likely word from the Vocabulary.

Characteristics: 
a. It ignores word order
b. Uses both preciding and following context words
c. Computation complexity: 
      Q = N x D + D x log₂(V)
      where N is context size
            D is embedding dimension
            V is Vocabulary size

Skip-Gram:

Similar to CBOW but is inverted, a target word is given to a projection layer which produces context words around the target word, making
it better for semantic relationships.

Algorithm ->

1. Target selection: A single word w1 is selected as the the input.

2. One hot encoding: The target word is converted into a one-hot encoded vector.

3. Projection: The target word vector is mapped directly to continuos embedding layer(dimensionality D). There is no averaging or summing because there is only one input word.

4. Prediction: The model uses this single vector to predict multiple context words withing a specified range R(eg. prediction wt-2,wt-1,wt+1,wt+2)

Characteristics:
a. It does not average vectors together, which allows it to represent rare words and finer semantic details better than CBOW.
b. It gives less weight to distant context words by sampling them less frequently during training.
c. Computation complexity:
      Q=C×(D+D×log₂(V))
      where C is the maximum distance of the words.
            D is the embedding dimension.
            V is the Vocabulary size.

3. Dataset,Baselines and Evaluation metrics

To train the model at its absolute they used they used the google news dataset with 6 billion words
To prune the vocabulary they restricted it to the top 1 million most frequent words, mostly to avoid typos and repeatitions

Sub-sampling of frequent words: The dataset naturally contains millions of occurrences of words like "the","a" etc., these words have negligible contribution to semantic relations, so they devised a method to randomly discard them during training based on their frequency.
This sped up training as it reduced the batch size by 20-30%

They also used various datasets with 732 Million words to train the model on skip-gram as well as CBOW algorithms
Refer to table 5 in the research paper for comparison of models

The test set: They manually constructed a dataset of 19544 analogy questions
Two Distinct Categories:

1. Semantic Analogies (8,869 questions): Tests meaning and real-world relationships.
      Examples: City-in-State (Chicago:Illinois :: Houston:Texas), Family relationships (brother:sister :: grandson:granddaughter).

2. Syntactic Analogies (10,675 questions): Tests grammar and tense.
      Examples: Adjective-to-Adverb (apparent:apparently :: rapid:rapidly), Past-Tense (walking:walked :: swimming:swam).

The Strict Scoring Rule: To solve "A is to B as C is to D", they calculate Vector(X)=Vector(B)−Vector(A)+Vector(C). They then scan the entire 1-million-word vocabulary to find the vector with the highest cosine similarity to X.

The Catch: If the closest vector is not the exact string for D, it is marked as 0% accurate. There is no partial credit, making this an incredibly difficult benchmark.

To prove their claim that "simple is better," they had to beat the state-of-the-art complex models of 2013.

Feedforward NNLM (Neural Network Language Model):It used an input layer, a dense projection layer, a non-linear hidden layer, and an output layer.

The Problem: That hidden layer required massive matrix multiplications for every single training step, meaning researchers could only afford to train it on a few million words before it took weeks to process.

RNNLM (Recurrent Neural Network Language Model):

This model processed text sequentially, maintaining a "memory" of past words. It did not have a projection layer; it fed inputs directly into a non-linear hidden layer.

The Problem: While great at predicting the next word in a sentence, it was even slower to train than the NNLM and produced inferior standalone word vectors.

The Final Comparison: The authors showed that while an NNLM took 14 days to train on a small dataset, their simple Skip-Gram model could train on 1 billion words in just a day, and completely destroyed the NNLM's accuracy on the 19,544-question test set.

Refer to table 4 for all such comparisons with old RNNLMs and NNLMs