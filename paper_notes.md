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

