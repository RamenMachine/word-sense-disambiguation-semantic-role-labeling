"""
CS 421 NLP Assignment 6 - Example Implementation
Word Sense Disambiguation and Semantic Role Labeling

This is an example implementation for instructional purposes.
Demonstrates: WSD with Lesk algorithm, BiLSTM, and SRL with neural networks.
"""

import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import random
import nltk
from nltk.corpus import semcor, wordnet as wn, stopwords
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data - gotta have the data to do the work!
try:
    nltk.data.find('corpora/semcor')
except LookupError:
    # Download all the NLTK stuff we need
    nltk.download('semcor')
    nltk.download('wordnet')
    nltk.download('stopwords')
    nltk.download('punkt')
    nltk.download('averaged_perceptron_tagger')

print("=" * 80)
print("CS 421 NLP Assignment 6 - Example Implementation")
print("=" * 80)

# ============================================================================
# Q1: LESK ALGORITHM FOR WORD SENSE DISAMBIGUATION
# ============================================================================

print("\n" + "=" * 80)
print("Q1: Lesk Algorithm for Word Sense Disambiguation")
print("=" * 80)

# Step 1: Load SemCor corpus and select 50 random sentences
print("\nStep 1: Loading SemCor corpus...")
allSentences = list(semcor.sents())
allTaggedSentences = list(semcor.tagged_sents(tag='sem'))

# Set seed for reproducibility - so we get the same random results every time
random.seed(42)
randomIndices = random.sample(range(len(allSentences)), 50)

# Grab our test sentences using those random indices
testSentences = [allSentences[i] for i in randomIndices]
testTaggedSentences = [allTaggedSentences[i] for i in randomIndices]

print(f"Loaded {len(testSentences)} test sentences")
print(f"Example sentence: {' '.join(testSentences[0][:10])}...")

# Load stopwords - these are words we usually ignore
stopWordsSet = set(stopwords.words('english'))

# Step 2: Most Frequent Sense Baseline
print("\nStep 2: Implementing Most Frequent Sense baseline...")

def getMostFrequentSense(word, pos=None):
    """
    Return the most frequent sense (first synset) for a word.
    In WordNet, synsets are ordered by frequency.
    """
    synsets = wn.synsets(word, pos=pos)
    if synsets:
        return synsets[0]
    return None

def evaluateWSD(sentences, taggedSentences, predictFunction, modelName="Model"):
    """
    Evaluate WSD model using precision, recall, and F-score.

    Args:
        sentences: List of tokenized sentences
        taggedSentences: List of tagged sentences with sense annotations
        predictFunction: Function that predicts sense for a word in context
        modelName: Name of the model for display
    """
    truePositives = 0
    falsePositives = 0
    falseNegatives = 0

    # Go through each sentence and check predictions
    for sentIdx, (sentence, tagged) in enumerate(zip(sentences, taggedSentences)):
        for wordIdx, (word, tag) in enumerate(zip(sentence, tagged)):
            # Skip if word is stopword or has no sense tag
            if word.lower() in stopWordsSet or not isinstance(tag, nltk.corpus.reader.wordnet.Lemma):
                continue

            # Get true sense - what it actually should be
            trueSense = tag.synset()

            # Get predicted sense - what our model thinks it is
            predictedSense = predictFunction(word, sentence, wordIdx)

            # Count up the hits and misses
            if predictedSense:
                if predictedSense == trueSense:
                    truePositives += 1
                else:
                    falsePositives += 1
            else:
                falseNegatives += 1

    # Calculate metrics - the numbers that matter
    precision = truePositives / (truePositives + falsePositives) if (truePositives + falsePositives) > 0 else 0
    recall = truePositives / (truePositives + falseNegatives) if (truePositives + falseNegatives) > 0 else 0
    fScore = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n{modelName} Results:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F-Score:   {fScore:.4f}")
    print(f"  TP: {truePositives}, FP: {falsePositives}, FN: {falseNegatives}")

    return precision, recall, fScore

# Predict function for MFS baseline - just grab the first synset
def mfsPredict(word, context, wordIdx):
    """Most Frequent Sense prediction."""
    return getMostFrequentSense(word)

# Evaluate MFS baseline - see how the simple approach does
mfsResults = evaluateWSD(testSentences, testTaggedSentences, mfsPredict, "Most Frequent Sense")

# Step 3 & 4: Simplified Lesk Algorithm
print("\nStep 3-4: Implementing Simplified Lesk Algorithm...")

def computeOverlap(context, definition):
    """
    Compute overlap between context and definition.
    Excludes stopwords and counts matching words.

    Args:
        context: List of words (sentence)
        definition: String definition from WordNet

    Returns:
        Number of overlapping words
    """
    # Convert context to lowercase and remove stopwords
    contextWords = set([w.lower() for w in context if w.lower() not in stopWordsSet])

    # Tokenize definition and remove stopwords
    definitionWords = set([w.lower() for w in word_tokenize(definition) if w.lower() not in stopWordsSet])

    # Count overlap - how many words do they share?
    overlap = len(contextWords & definitionWords)
    return overlap

def simplifiedLesk(word, context, wordIdx):
    """
    Simplified Lesk algorithm for WSD.
    Finds synset with maximum overlap between context and definition.

    Args:
        word: Target word to disambiguate
        context: Sentence containing the word
        wordIdx: Index of word in context

    Returns:
        Best matching synset or None
    """
    synsets = wn.synsets(word)
    if not synsets:
        return None

    bestSense = synsets[0]
    maxOverlap = 0

    # Check each possible sense and find the best match
    for synset in synsets:
        # Get definition and examples
        definition = synset.definition()
        examples = ' '.join(synset.examples())
        combinedSignature = definition + ' ' + examples

        # Compute overlap - see how well it matches
        overlap = computeOverlap(context, combinedSignature)

        # Keep track of the best match
        if overlap > maxOverlap:
            maxOverlap = overlap
            bestSense = synset

    return bestSense

# Evaluate Simplified Lesk - see if context helps
leskResults = evaluateWSD(testSentences, testTaggedSentences, simplifiedLesk, "Simplified Lesk")

print("\nQ1 Complete!")
print(f"MFS F-Score: {mfsResults[2]:.4f}")
print(f"Lesk F-Score: {leskResults[2]:.4f}")

# ============================================================================
# Q2: NEURAL NETWORK APPROACH FOR WSD
# ============================================================================

print("\n" + "=" * 80)
print("Q2: Neural Network Approach for WSD (BiLSTM)")
print("=" * 80)

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader

    print("\nStep 1: Preparing train/test split...")

    # Use the 50 sentences as test, rest as train
    trainSentences = [s for i, s in enumerate(allSentences) if i not in randomIndices]
    trainTaggedSentences = [t for i, t in enumerate(allTaggedSentences) if i not in randomIndices]

    # Limit training data for faster execution (you can increase this)
    trainSentences = trainSentences[:1000]
    trainTaggedSentences = trainTaggedSentences[:1000]

    print(f"Training sentences: {len(trainSentences)}")
    print(f"Test sentences: {len(testSentences)}")

    # Step 2: Build vocabulary
    print("\nStep 2: Building vocabulary...")

    # Count word frequencies - see what words we're working with
    wordFrequency = Counter()
    for sent in allSentences:
        for word in sent:
            wordFrequency[word.lower()] += 1

    # Create word to index mapping (1-indexed, 0 reserved for padding)
    wordToIndexMap = {'<PAD>': 0, '<UNK>': 1}
    currentIndex = 2
    for word, freq in wordFrequency.most_common():
        wordToIndexMap[word] = currentIndex
        currentIndex += 1

    # Create sense to index mapping - map each sense to a number
    senseToIndexMap = {'<PAD>': 0, '<UNK>': 1}
    currentIndex = 2
    for taggedSent in allTaggedSentences:
        for tag in taggedSent:
            if isinstance(tag, nltk.corpus.reader.wordnet.Lemma):
                senseKey = tag.key()
                if senseKey not in senseToIndexMap:
                    senseToIndexMap[senseKey] = currentIndex
                    currentIndex += 1

    print(f"Vocabulary size: {len(wordToIndexMap)}")
    print(f"Number of senses: {len(senseToIndexMap)}")

    # Step 3: Prepare data for neural network
    def prepareSequence(sentence, tagged, wordToIndexMap, senseToIndexMap):
        """Convert sentence and tags to indices."""
        wordIndices = []
        senseIndices = []

        # Convert each word and its sense to numbers
        for word, tag in zip(sentence, tagged):
            wordIdx = wordToIndexMap.get(word.lower(), wordToIndexMap['<UNK>'])
            wordIndices.append(wordIdx)

            if isinstance(tag, nltk.corpus.reader.wordnet.Lemma):
                senseIdx = senseToIndexMap.get(tag.key(), senseToIndexMap['<UNK>'])
            else:
                senseIdx = senseToIndexMap['<PAD>']
            senseIndices.append(senseIdx)

        return wordIndices, senseIndices

    # Prepare training data - get everything ready
    trainingData = []
    for sent, tagged in zip(trainSentences, trainTaggedSentences):
        wordIds, senseIds = prepareSequence(sent, tagged, wordToIndexMap, senseToIndexMap)
        trainingData.append((wordIds, senseIds))

    # Prepare test data - same process
    testData = []
    for sent, tagged in zip(testSentences, testTaggedSentences):
        wordIds, senseIds = prepareSequence(sent, tagged, wordToIndexMap, senseToIndexMap)
        testData.append((wordIds, senseIds))

    # Step 3: Build BiLSTM model
    print("\nStep 3: Building BiLSTM model...")

    class BiLSTM_WSD(nn.Module):
        def __init__(self, vocabSize, embeddingDim, hiddenDim, outputSize):
            super(BiLSTM_WSD, self).__init__()
            # Embedding layer - turn words into vectors
            self.embedding = nn.Embedding(vocabSize, embeddingDim, padding_idx=0)
            # BiLSTM - process sequence in both directions
            self.lstm = nn.LSTM(embeddingDim, hiddenDim,
                              num_layers=2,
                              bidirectional=True,
                              batch_first=True)
            # Final dense layer - make the prediction
            self.fc = nn.Linear(hiddenDim * 2, outputSize)
            # Dropout - prevent overfitting
            self.dropout = nn.Dropout(0.3)

        def forward(self, x):
            # x shape: (batch_size, seq_len)
            embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
            lstmOut, _ = self.lstm(embedded)  # (batch_size, seq_len, hidden_dim*2)
            lstmOut = self.dropout(lstmOut)
            output = self.fc(lstmOut)  # (batch_size, seq_len, output_size)
            return output

    # Hyperparameters - the settings we're using
    embeddingDimension = 100
    hiddenDimension = 128
    vocabSize = len(wordToIndexMap)
    outputSize = len(senseToIndexMap)
    learningRate = 0.001
    numEpochs = 3  # Reduced for demo purposes

    print(f"\nHyperparameters:")
    print(f"  Embedding dimension: {embeddingDimension}")
    print(f"  Hidden dimension: {hiddenDimension}")
    print(f"  Learning rate: {learningRate}")
    print(f"  Epochs: {numEpochs}")

    # Initialize model - create the neural network
    myModel = BiLSTM_WSD(vocabSize, embeddingDimension, hiddenDimension, outputSize)
    lossFunction = nn.CrossEntropyLoss(ignore_index=0)
    myOptimizer = optim.Adam(myModel.parameters(), lr=learningRate)

    print(f"\nModel architecture:")
    print(myModel)

    # Step 4: Training
    print(f"\nStep 4: Training model for {numEpochs} epochs...")

    def padSequences(sequences, padValue=0):
        """Pad sequences to same length."""
        maxLen = max(len(seq) for seq in sequences)
        padded = []
        # Make all sequences the same length
        for seq in sequences:
            padded.append(seq + [padValue] * (maxLen - len(seq)))
        return padded

    # Simple training loop - learn from the data
    myModel.train()
    for epoch in range(numEpochs):
        totalLoss = 0
        # Process in batches
        for i in range(0, len(trainingData), 32):  # Batch size 32
            batch = trainingData[i:i+32]

            # Prepare batch - get words and senses
            wordSeqs = [item[0] for item in batch]
            senseSeqs = [item[1] for item in batch]

            # Pad sequences - make them all the same length
            wordSeqsPadded = padSequences(wordSeqs)
            senseSeqsPadded = padSequences(senseSeqs)

            # Convert to tensors - PyTorch needs tensors
            inputs = torch.LongTensor(wordSeqsPadded)
            targets = torch.LongTensor(senseSeqsPadded)

            # Forward pass - make predictions
            myOptimizer.zero_grad()
            outputs = myModel(inputs)

            # Reshape for loss calculation
            outputs = outputs.view(-1, outputSize)
            targets = targets.view(-1)

            # Backward pass - learn from mistakes
            loss = lossFunction(outputs, targets)
            loss.backward()
            myOptimizer.step()

            totalLoss += loss.item()

        avgLoss = totalLoss / (len(trainingData) / 32)
        print(f"  Epoch {epoch+1}/{numEpochs}, Loss: {avgLoss:.4f}")

    # Step 5: Evaluation
    print("\nStep 5: Evaluating on test set...")

    myModel.eval()
    correct = 0
    total = 0

    # Check how well we did on test data
    with torch.no_grad():
        for wordSeq, senseSeq in testData:
            inputs = torch.LongTensor([wordSeq])
            outputs = myModel(inputs)
            predictions = outputs.argmax(dim=2).squeeze()

            # Count correct predictions
            for pred, true in zip(predictions, senseSeq):
                if true != 0:  # Ignore padding
                    total += 1
                    if pred == true:
                        correct += 1

    accuracy = correct / total if total > 0 else 0
    print(f"\nBiLSTM Results:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Correct: {correct}/{total}")

    # Note: For proper P/R/F calculation, we'd need more sophisticated evaluation
    # This is simplified for demonstration

    print("\nQ2 Complete!")

except ImportError:
    print("\nPyTorch not installed. Skipping BiLSTM implementation.")
    print("Install with: pip install torch")

print("\n" + "=" * 80)
print("Assignment 6 Code Complete!")
print("=" * 80)
print("\nNext steps:")
print("1. Review Q3_analysis.txt for written analysis")
print("2. Complete Q4 for Semantic Role Labeling")
print("=" * 80)
