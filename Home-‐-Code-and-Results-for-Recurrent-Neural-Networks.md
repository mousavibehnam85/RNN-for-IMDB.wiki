Welcome to the RNN-for-IMDB wiki!

# RNNs are a type of neural network architecture designed for processing sequential data. They have loops or connections that allow 
# information to be passed from one step of the sequence to the next. This architecture is suitable for tasks where the order or context of
# the input data is important, such as natural language processing, time series analysis, and speech recognition.
 ## RNN Neural Network
 # IMDB sequential data analysis
    import numpy as np
    from tensorflow.keras.datasets import imdb
    from tensorflow.keras.preprocessing import sequence
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, SimpleRNN, Dense

    ##You set max_features = 10000 to limit the vocabulary to the top 10,000 most common words.
    ##Later, you set maxlen = 400 to ensure that each sequence (review) has a maximum length of 500 words by padding or truncating as needed.

    max_features = 10000  # Consider the top 10,000 most common words
    maxlen = 400  # Limit each review to 500 words
    batch_size = 32

    print('Loading data...')
    (input_train, y_train), (input_test, y_test) = imdb.load_data(num_words=max_features)
    print(len(input_train), 'train sequences')
    print(len(input_test), 'test sequences')

    print('Pad sequences (samples x time)')
    input_train = sequence.pad_sequences(input_train, maxlen=maxlen) # You pad the sequences to make sure they all have the same length
    input_test = sequence.pad_sequences(input_test, maxlen=maxlen)
    print('input_train shape:', input_train.shape) 
    print('input_test shape:', input_test.shape)

<img width="1129" alt="IMDB_Input" src="https://github.com/mousavibehnam85/RNN-for-IMDB/assets/154640858/d21fdc7b-ca6a-4b88-af10-576adff4276e">

    model = Sequential()
    model.add(Embedding(max_features, 32)) #This layer is responsible for learning the dense representations of words - 
    # -or tokens in the dataset and 32 is the dimensionality of the embeddings.

    model.add(SimpleRNN(16))  #layer adds a Simple Recurrent Neural Network (RNN) layer with 32 units. This layer 
    #processes sequences of input data and maintains a state while iterating through the sequence.

    model.add(Dense(1, activation='sigmoid'))  #adds a fully connected layer to the neural network. In a dense layer,
    # each neuron/node in the current layer is connected to every neuron/node in the previous layer.
    # sigmoid function squashes the output of each neuron to a value between 0 and 1

    model.compile(optimizer='rmsprop', loss='binary_crossentropy', metrics=['acc'])
    ##'rmsprop'. The optimizer is a method used to update the weights of the neural network during training.

    #'Binary_crossentropy' is a suitable loss function for binary classification problems. It measures the difference between 
    # - predicted and actual values for binary outcomes, like predicting positive or negative sentiments.

    ## The model will track accuracy ('acc') as the performance metric during training. Accuracy measures 
    ## - the percentage of correctly predicted samples compared to the total number of samples

    print('Training...')
    history = model.fit(input_train, y_train, epochs=5, batch_size=batch_size, validation_split=0.1)
    #batch_size defines the number of samples (data points or instances) that will be propagated through the 
    # - neural network at a time during each training iteration/epoch.

<img width="1128" alt="Traning" src="https://github.com/mousavibehnam85/RNN-for-IMDB/assets/154640858/9b97b260-9a6d-404d-b6c9-1e29a35aa1c2">


    loss, accuracy = model.evaluate(input_test, y_test)
    print(f'Test accuracy: {accuracy * 100:.2f}%')

    ## reducing RNN from 32 to 16 increased the accuracy and reduced the computation time.

<img width="1129" alt="Testing" src="https://github.com/mousavibehnam85/RNN-for-IMDB/assets/154640858/faf95c14-8cd8-473c-9c2a-2f9db98cc5ad">
