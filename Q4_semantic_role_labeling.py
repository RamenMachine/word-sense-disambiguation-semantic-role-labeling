"""
CS 421 NLP Assignment 6 - Question 4
Semantic Role Labeling with Neural Networks

This demonstrates SRL using the CoNLL-2012 OntoNotes dataset.
Implements a sequence-to-sequence LSTM model for labeling semantic frames.
"""

import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("Q4: Semantic Role Labeling")
print("=" * 80)

# ============================================================================
# Step 1: Load CoNLL-2012 OntoNotes Dataset
# ============================================================================

print("\nStep 1: Loading CoNLL-2012 OntoNotes dataset...")

try:
    from datasets import load_dataset

    # Trying to grab the real dataset from HuggingFace
    print("Loading dataset from HuggingFace...")
    myDataset = load_dataset("contonotes/conll2012_ontonotesv5", "english_v4", trust_remote_code=True)

    # Sweet, we got the data! Let's see what we're working with
    print(f"Dataset loaded successfully!")
    print(f"Train set size: {len(myDataset['train'])}")
    print(f"Test set size: {len(myDataset['test'])}")

except Exception as e:
    # Oops, the real dataset didn't work, time to make some fake data
    print(f"\nNote: HuggingFace dataset loading failed: {e}")
    print("Creating synthetic example data for demonstration...")

    # Making up some training examples because we can't get the real ones
    fakeTrainingData = [
        {
            'sentences': {
                'words': ['We', 'respectfully', 'invite', 'you', 'to', 'watch', 'a', 'special', 'edition', '.'],
                'predicate_lemmas': ['_', '_', 'invite', '_', '_', 'watch', '_', '_', '_', '_'],
                'srl_frames': [
                    ['_', '_', '(V*)', '(ARG1*)', '_', '_', '_', '_', '_', '_'],
                    ['_', '_', '_', '_', '_', '(V*)', '(ARG0*)', '_', '(ARG1*)', '_']
                ]
            }
        },
        {
            'sentences': {
                'words': ['The', 'company', 'announced', 'new', 'products', 'yesterday', '.'],
                'predicate_lemmas': ['_', '_', 'announce', '_', '_', '_', '_'],
                'srl_frames': [
                    ['(ARG0*)', '(ARG0*)', '(V*)', '(ARG1*)', '(ARG1*)', '(ARGM-TMP*)', '_']
                ]
            }
        },
        {
            'sentences': {
                'words': ['John', 'gave', 'Mary', 'a', 'book', 'in', 'the', 'library', '.'],
                'predicate_lemmas': ['_', 'give', '_', '_', '_', '_', '_', '_', '_'],
                'srl_frames': [
                    ['(ARG0*)', '(V*)', '(ARG2*)', '(ARG1*)', '(ARG1*)', '(ARGM-LOC*)', '(ARGM-LOC*)', '(ARGM-LOC*)', '_']
                ]
            }
        }
    ]

    # And some test examples too
    fakeTestData = [
        {
            'sentences': {
                'words': ['She', 'reads', 'books', 'every', 'day', '.'],
                'predicate_lemmas': ['_', 'read', '_', '_', '_', '_'],
                'srl_frames': [
                    ['(ARG0*)', '(V*)', '(ARG1*)', '(ARGM-TMP*)', '(ARGM-TMP*)', '_']
                ]
            }
        }
    ]

    # Put it all together in a dictionary
    myDataset = {
        'train': fakeTrainingData,
        'test': fakeTestData
    }

    print(f"Created {len(myDataset['train'])} training examples")
    print(f"Created {len(myDataset['test'])} test examples")

# ============================================================================
# Step 2: Extract and Restructure Data
# ============================================================================

print("\nStep 2: Extracting and restructuring SRL data...")

def grabSemanticRoles(datasetSplit):
    """
    Extract SRL data and create one row per predicate.

    For sentences with multiple predicates, split into separate rows.
    Each row contains: words, predicate_lemma, srl_frame
    """
    myData = []

    # Go through each example and pull out the good stuff
    for example in datasetSplit:
        sentences = example['sentences']
        words = sentences['words']
        predicateLemmas = sentences['predicate_lemmas']
        srlFrames = sentences['srl_frames']

        # Handle each predicate separately because sentences can have multiple
        for frameIdx, srlFrame in enumerate(srlFrames):
            # Find the predicate for this frame - it's like a treasure hunt!
            predicate = None
            for idx, lemma in enumerate(predicateLemmas):
                if lemma != '_' and '(V*)' in srlFrame[idx]:
                    predicate = lemma
                    break

            # If we found a predicate, add it to our collection
            if predicate:
                myData.append({
                    'words': words,
                    'predicate_lemma': predicate,
                    'srl_frame': srlFrame
                })

    return pd.DataFrame(myData)

# Extract data from both train and test sets
trainingDataFrame = grabSemanticRoles(myDataset['train'])
testDataFrame = grabSemanticRoles(myDataset['test'])

print(f"\nExtracted training examples: {len(trainingDataFrame)}")
print(f"Extracted test examples: {len(testDataFrame)}")

# Let's peek at what one example looks like
print("\nExample training instance:")
print(trainingDataFrame.iloc[0])

# ============================================================================
# Step 3: Build Vocabularies
# ============================================================================

print("\nStep 3: Building vocabularies...")

# Count how many times each word appears - frequency matters!
wordFrequency = Counter()
for words in trainingDataFrame['words']:
    for word in words:
        wordFrequency[word.lower()] += 1

# Create word to index mapping (1-indexed, 0 for padding)
# This is like giving each word a unique ID number
wordToIndexMap = {'<PAD>': 0, '<UNK>': 1}
currentIndex = 2
for word, freq in wordFrequency.most_common():
    wordToIndexMap[word] = currentIndex
    currentIndex += 1

print(f"Word vocabulary size: {len(wordToIndexMap)}")

# Build SRL frame label vocabulary - these are the roles we're looking for
srlLabelSet = set(['O'])  # O for non-argument
for frames in trainingDataFrame['srl_frame']:
    for label in frames:
        if label != '_':
            # Clean up label (remove parentheses and asterisks)
            # Getting rid of all that extra punctuation
            cleanLabel = label.replace('(', '').replace(')', '').replace('*', '')
            srlLabelSet.add(cleanLabel)

# Create another mapping for SRL labels to indices
roleToIndexMap = {'<PAD>': 0}
currentIndex = 1
for label in sorted(srlLabelSet):
    roleToIndexMap[label] = currentIndex
    currentIndex += 1

print(f"SRL label vocabulary size: {len(roleToIndexMap)}")
print(f"SRL labels: {list(roleToIndexMap.keys())}")

# ============================================================================
# Step 4: Convert to Indices and Pad Sequences
# ============================================================================

print("\nStep 4: Converting to indices and padding...")

def scrubTheLabel(label):
    """Clean SRL label by removing special characters."""
    if label == '_':
        return 'O'
    # Strip out all the fancy formatting
    return label.replace('(', '').replace(')', '').replace('*', '')

def prepTheSequence(row, wordToIndexMap, roleToIndexMap, maxLength):
    """
    Convert words and SRL frames to indices and pad to max_len.

    Args:
        row: DataFrame row with 'words', 'predicate_lemma', 'srl_frame'
        wordToIndexMap: Word vocabulary
        roleToIndexMap: SRL label vocabulary
        maxLength: Maximum sequence length

    Returns:
        wordIndices, predicateIndicator, srlIndices (all padded)
    """
    words = row['words']
    predicate = row['predicate_lemma']
    srlFrame = row['srl_frame']

    # Convert words to indices - turning words into numbers
    wordIndices = [wordToIndexMap.get(w.lower(), wordToIndexMap['<UNK>']) for w in words]

    # Create predicate indicator (1 if word is predicate, 0 otherwise)
    # This tells the model which word is the main verb/action
    predicateIndicator = [1 if w.lower() == predicate.lower() else 0 for w in words]

    # Convert SRL labels to indices - more number conversions
    srlIndices = [roleToIndexMap.get(scrubTheLabel(label), roleToIndexMap['O']) for label in srlFrame]

    # Pad to max_len - making everything the same length
    while len(wordIndices) < maxLength:
        wordIndices.append(0)
        predicateIndicator.append(0)
        srlIndices.append(0)

    # Truncate if necessary - chop off the excess
    wordIndices = wordIndices[:maxLength]
    predicateIndicator = predicateIndicator[:maxLength]
    srlIndices = srlIndices[:maxLength]

    return wordIndices, predicateIndicator, srlIndices

# Find maximum sequence length - need to know how long our longest sentence is
maxSequenceLength = max(
    max(len(words) for words in trainingDataFrame['words']),
    max(len(words) for words in testDataFrame['words'])
)
print(f"Maximum sequence length: {maxSequenceLength}")

# Prepare training data - getting everything ready for the model
trainingWordIndices = []
trainingPredicateFlags = []
trainingLabels = []

for _, row in trainingDataFrame.iterrows():
    wordIds, predIds, srlIds = prepTheSequence(row, wordToIndexMap, roleToIndexMap, maxSequenceLength)
    trainingWordIndices.append(wordIds)
    trainingPredicateFlags.append(predIds)
    trainingLabels.append(srlIds)

# Convert to numpy arrays because that's what PyTorch likes
trainingWordIndices = np.array(trainingWordIndices)
trainingPredicateFlags = np.array(trainingPredicateFlags)
trainingLabels = np.array(trainingLabels)

# Prepare test data - same process for the test set
testWordIndices = []
testPredicateFlags = []
testLabels = []

for _, row in testDataFrame.iterrows():
    wordIds, predIds, srlIds = prepTheSequence(row, wordToIndexMap, roleToIndexMap, maxSequenceLength)
    testWordIndices.append(wordIds)
    testPredicateFlags.append(predIds)
    testLabels.append(srlIds)

testWordIndices = np.array(testWordIndices)
testPredicateFlags = np.array(testPredicateFlags)
testLabels = np.array(testLabels)

print(f"\nTraining data shape:")
print(f"  Words: {trainingWordIndices.shape}")
print(f"  Predicate indicators: {trainingPredicateFlags.shape}")
print(f"  SRL labels: {trainingLabels.shape}")

# ============================================================================
# Step 5: Build Neural Network Model
# ============================================================================

print("\nStep 5: Building neural network model for SRL...")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    class SemanticRoleLabeler(nn.Module):
        """
        Semantic Role Labeling model using LSTM + TimeDistributed Dense

        Architecture:
        - Embedding layer for words
        - Additional embedding for predicate indicators
        - LSTM layers for sequence processing
        - TimeDistributed (implemented via reshaping) Dense layer
        - Softmax output for each token
        """
        def __init__(self, vocabSize, embeddingDim, hiddenDim, outputSize):
            super(SemanticRoleLabeler, self).__init__()

            # Word embeddings - turning words into vectors
            self.wordEmbedding = nn.Embedding(vocabSize, embeddingDim, padding_idx=0)

            # Predicate indicator embedding - special marker for the main verb
            self.predicateEmbedding = nn.Embedding(2, 10)  # Binary: 0 or 1

            # LSTM layers - the brain of the operation
            self.lstmLayer1 = nn.LSTM(
                embeddingDim + 10,  # word embedding + predicate embedding
                hiddenDim,
                batch_first=True,
                bidirectional=False
            )
            # Second LSTM layer for more processing power
            self.lstmLayer2 = nn.LSTM(
                hiddenDim,
                hiddenDim // 2,
                batch_first=True,
                bidirectional=False
            )

            # Dropout for regularization - prevents overfitting
            self.dropoutLayer = nn.Dropout(0.3)

            # Dense layers (TimeDistributed) - final decision making
            self.denseLayer1 = nn.Linear(hiddenDim // 2, 64)
            self.denseLayer2 = nn.Linear(64, outputSize)

            self.activationFunction = nn.ReLU()

        def forward(self, wordIds, predIds):
            """
            Forward pass

            Args:
                wordIds: (batch_size, seq_len)
                predIds: (batch_size, seq_len)

            Returns:
                output: (batch_size, seq_len, output_size)
            """
            # Get embeddings - convert IDs to vectors
            wordEmbeddings = self.wordEmbedding(wordIds)  # (batch, seq_len, emb_dim)
            predicateEmbeddings = self.predicateEmbedding(predIds)  # (batch, seq_len, 10)

            # Concatenate embeddings - combine word and predicate info
            combinedEmbeddings = torch.cat([wordEmbeddings, predicateEmbeddings], dim=2)  # (batch, seq_len, emb_dim+10)

            # LSTM layers - process the sequence
            lstm1Output, _ = self.lstmLayer1(combinedEmbeddings)
            lstm1Output = self.dropoutLayer(lstm1Output)

            # Second LSTM pass
            lstm2Output, _ = self.lstmLayer2(lstm1Output)
            lstm2Output = self.dropoutLayer(lstm2Output)

            # TimeDistributed Dense layers - make predictions at each time step
            # Process each time step through same dense layer
            dense1Output = self.activationFunction(self.denseLayer1(lstm2Output))  # (batch, seq_len, 64)
            finalOutput = self.denseLayer2(dense1Output)  # (batch, seq_len, output_size)

            return finalOutput

    # Hyperparameters - these are the knobs we can tune
    embeddingDimension = 100
    hiddenDimension = 128
    vocabSize = len(wordToIndexMap)
    outputSize = len(roleToIndexMap)
    learningRate = 0.001
    numEpochs = 10
    batchSize = 16

    print(f"\nModel hyperparameters:")
    print(f"  Embedding dimension: {embeddingDimension}")
    print(f"  Hidden dimension: {hiddenDimension}")
    print(f"  Vocabulary size: {vocabSize}")
    print(f"  Output size (SRL labels): {outputSize}")
    print(f"  Learning rate: {learningRate}")
    print(f"  Epochs: {numEpochs}")
    print(f"  Batch size: {batchSize}")

    # Initialize model - create the actual neural network
    myModel = SemanticRoleLabeler(vocabSize, embeddingDimension, hiddenDimension, outputSize)
    lossFunction = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
    myOptimizer = optim.Adam(myModel.parameters(), lr=learningRate)

    print(f"\nModel architecture:")
    print(myModel)

    # ========================================================================
    # Step 6: Training
    # ========================================================================

    print(f"\nStep 6: Training model...")

    # Convert to PyTorch tensors - PyTorch needs tensors, not numpy arrays
    trainingWordsTensor = torch.LongTensor(trainingWordIndices)
    trainingPredTensor = torch.LongTensor(trainingPredicateFlags)
    trainingLabelsTensor = torch.LongTensor(trainingLabels)

    myModel.train()
    for epoch in range(numEpochs):
        totalLoss = 0
        numBatches = 0

        # Mini-batch training - process data in chunks
        for i in range(0, len(trainingWordsTensor), batchSize):
            batchWords = trainingWordsTensor[i:i+batchSize]
            batchPred = trainingPredTensor[i:i+batchSize]
            batchLabels = trainingLabelsTensor[i:i+batchSize]

            # Forward pass - let the model make predictions
            myOptimizer.zero_grad()
            modelOutputs = myModel(batchWords, batchPred)

            # Reshape for loss calculation
            # outputs: (batch, seq_len, num_classes)
            # targets: (batch, seq_len)
            outputsFlat = modelOutputs.view(-1, outputSize)
            targetsFlat = batchLabels.view(-1)

            # Calculate loss - how wrong are we?
            currentLoss = lossFunction(outputsFlat, targetsFlat)

            # Backward pass - learn from mistakes
            currentLoss.backward()
            myOptimizer.step()

            totalLoss += currentLoss.item()
            numBatches += 1

        avgLoss = totalLoss / numBatches
        print(f"  Epoch {epoch+1}/{numEpochs}, Loss: {avgLoss:.4f}")

    # ========================================================================
    # Step 6: Evaluation
    # ========================================================================

    print("\nStep 6: Evaluating on test set...")

    # Convert test data to tensors - same conversion for test set
    testWordsTensor = torch.LongTensor(testWordIndices)
    testPredTensor = torch.LongTensor(testPredicateFlags)
    testLabelsTensor = torch.LongTensor(testLabels)

    myModel.eval()

    # Calculate metrics - track how well we're doing
    correctGuesses = defaultdict(int)
    wrongGuesses = defaultdict(int)
    missedOnes = defaultdict(int)

    with torch.no_grad():
        modelOutputs = myModel(testWordsTensor, testPredTensor)
        predictions = modelOutputs.argmax(dim=2)

        # Compare predictions with actual labels
        for predSeq, trueSeq in zip(predictions, testLabelsTensor):
            for pred, true in zip(predSeq, trueSeq):
                predLabel = pred.item()
                trueLabel = true.item()

                if trueLabel == 0:  # Skip padding
                    continue

                # Count correct and incorrect predictions
                if predLabel == trueLabel:
                    correctGuesses[trueLabel] += 1
                else:
                    wrongGuesses[predLabel] += 1
                    missedOnes[trueLabel] += 1

    # Calculate overall metrics - the big picture stats
    totalCorrect = sum(correctGuesses.values())
    totalWrong = sum(wrongGuesses.values())
    totalMissed = sum(missedOnes.values())

    precision = totalCorrect / (totalCorrect + totalWrong) if (totalCorrect + totalWrong) > 0 else 0
    recall = totalCorrect / (totalCorrect + totalMissed) if (totalCorrect + totalMissed) > 0 else 0
    fScore = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\nOverall Results:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F-Score:   {fScore:.4f}")

    # Per-label metrics - see how we did for each role type
    print(f"\nPer-label Results:")
    indexToRoleMap = {v: k for k, v in roleToIndexMap.items()}
    for labelIdx in sorted(correctGuesses.keys()):
        label = indexToRoleMap.get(labelIdx, f"Label{labelIdx}")
        tp = correctGuesses[labelIdx]
        fp = wrongGuesses.get(labelIdx, 0)
        fn = missedOnes.get(labelIdx, 0)

        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0

        print(f"  {label:15s} P:{p:.3f} R:{r:.3f} F:{f:.3f} (support: {tp+fn})")

    print("\nQ4 Complete!")

except ImportError:
    print("\nPyTorch not installed. Skipping neural SRL model.")
    print("Install with: pip install torch")

print("\n" + "=" * 80)
print("Semantic Role Labeling Implementation Complete!")
print("=" * 80)
