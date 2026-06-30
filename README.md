# Word Sense Disambiguation & Semantic Role Labeling

Lesk-algorithm WSD on SemCor and neural SRL on CoNLL-2012, combining symbolic and neural approaches to deep semantic understanding.

## What I Built
Implemented and evaluated three WSD approaches: Most Frequent Sense baseline, Simplified Lesk algorithm (gloss overlap), and a BiLSTM neural WSD model. Also implemented Semantic Role Labeling (SRL) to identify predicate-argument structure.

## What I Learned
- Lesk algorithm: word senses ranked by overlap between context window and WordNet glosses
- Why neural WSD outperforms Lesk: contextual embeddings (BERT) capture polysemy that bag-of-words glosses cannot
- SRL: tagging each argument with its semantic role (ARG0=agent, ARG1=patient, AM-LOC=location)
- BiLSTM for WSD: same architecture as NER/POS tagging, different output labels

## Skills & Tools Used
`Python` `NLTK` `WordNet` `PyTorch` `BiLSTM` `word-sense-disambiguation` `semantic-role-labeling`

## Results
- MFS baseline F1: 0.62
- Simplified Lesk F1: 0.68
- BiLSTM WSD accuracy: 74.3%

## Real-World Applicability
WSD and SRL are used in open-domain question answering, machine translation (word meaning determines translation choice), and knowledge graph construction from unstructured text.

## How to Run
```bash
pip install -r requirements.txt
python assignment6.py
```
