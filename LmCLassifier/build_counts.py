import argparse
from nltk.util import bigrams
from nltk import FreqDist
from collections import defaultdict
import os

os.makedirs("counts", exist_ok=True)
os.makedirs("counts2", exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument("-preprocess", action="store_true", help="Use preprocessed data for building counts")
parser.add_argument("-traineval", action="store_true", help="Use combined train and eval data for building counts")

args = parser.parse_args()

data = defaultdict(list)
if args.preprocess:
    input_file = "data-processed/train.txt"
elif args.traineval:
    input_file = "data-processed/train_and_eval.txt"
else:
    input_file = "data/train.txt"

with open(input_file, encoding="utf-8") as f:
    for line in f:
        label, text = line.strip().split("\t", 1)
        tokens = text.split()
        data[label].append(tokens)

for label, texts in data.items():
    all_tokens = []
    all_bigrams = []

    for text in texts:
        all_tokens.extend(text)
        all_bigrams.extend(list(bigrams(text)))

    # Para unigramas
    counter = FreqDist(all_tokens)

    with open(f"counts/unigrams_{label}.txt", "w", encoding="utf-8") as f:
        for word, count in counter.items():
            f.write(f"{word} {count}\n")

    # Para bigramas
    counter2 = FreqDist(all_bigrams)

    with open(f"counts2/bigrams_{label}.txt", "w", encoding="utf-8") as f:
        for (word1, word2), count in counter2.items():
            f.write(f"{word1} {word2} {count}\n")