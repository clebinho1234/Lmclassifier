import argparse
from nltk.util import bigrams
import math
import os

labels = ["GEOGRAPHY", "HISTORY", "LITERATURE", "MUSIC", "SCIENCE"]

def load_unigrams(path):
    model = {}

    with open(path, encoding="utf-8") as f:
        for line in f:
            word, count = line.strip().split()
            model[word] = int(count)

    return model

def load_bigrams(path):
    model = {}

    with open(path, encoding="utf-8") as f:
        for line in f:
            word1, word2, count = line.strip().split()
            model[(word1, word2)] = int(count)

    return model

def load_vocab():
    vocab = set()

    for label in labels:
        with open(f"counts/unigrams_{label}.txt", encoding="utf-8") as f:
            for line in f:
                word, _ = line.strip().split()
                vocab.add(word)

    return len(vocab)

def score_unigram(sentence, model):
    words = sentence.split()
    total_count = sum(model.values())
    score = 0.0

    for word in words:
        count = model.get(word, 0)

        
        prob = count / total_count
        score += math.log(prob) if prob > 0 else float("-inf")

    return score

def score_bigram(sentence, bigram_model, unigram_model):
    words = sentence.split()
    score = 0.0

    for w1, w2 in bigrams(words):
        count_bigram = bigram_model.get((w1, w2), 0)
        count_unigram = unigram_model.get(w1, 0)

        if count_bigram == 0 or count_unigram == 0:
            return float("-inf")
        
        prob = count_bigram / count_unigram
        score += math.log(prob)

    return score

def score_bigram_smooth(sentence, bigram_model, unigram_model, V, alpha=1):
    words = sentence.split()
    score = 0.0

    for w1, w2 in bigrams(words):
        count_bigram = bigram_model.get((w1, w2), 0)
        count_unigram = unigram_model.get(w1, 0)

        prob = (count_bigram + alpha) / (count_unigram + alpha * V)
        score += math.log(prob)

    return score

def score_interpolated(sentence, bigram_model, unigram_model, V, alpha=0.1, lambda_=0.6):
    words = sentence.split()
    score = 0.0

    total_unigrams = sum(unigram_model.values())

    w0 = words[0]
    count_w0 = unigram_model.get(w0, 0)
    prob0 = (count_w0 + alpha) / (total_unigrams + alpha * V)
    score += math.log(prob0)

    for w1, w2 in bigrams(words):
        count_bigram = bigram_model.get((w1, w2), 0)
        count_unigram_w1 = unigram_model.get(w1, 0)

        p_bigram = (count_bigram + alpha) / (count_unigram_w1 + alpha * V)

        count_w2 = unigram_model.get(w2, 0)
        p_unigram = (count_w2 + alpha) / (total_unigrams + alpha * V)

        prob = lambda_ * p_bigram + (1 - lambda_) * p_unigram

        score += math.log(prob)

    return score

parser = argparse.ArgumentParser()

parser.add_argument("-unigrams", action="store_true", help="Use unigram model")
parser.add_argument("-bigrams", action="store_true", help="Use bigram model")
parser.add_argument("-smooth", action="store_true", help="Use add-one smoothing for bigram model")
parser.add_argument("-interpolated", action="store_true", help="Use interpolated model")

parser.add_argument("modeldir", help="Directory containing unigram and bigram counts")
parser.add_argument("inputfile", help="File containing questions to classify")

args = parser.parse_args()

unigram_model = {}
bigram_model = {}

for label in labels:
    if args.unigrams:
        unigram_model[label] = load_unigrams(os.path.join(args.modeldir, f"unigrams_{label}.txt"))
    else:
        unigram_model[label] = load_unigrams(os.path.join("counts", f"unigrams_{label}.txt"))
        bigram_model[label] = load_bigrams(os.path.join(args.modeldir, f"bigrams_{label}.txt"))

V = load_vocab() if args.smooth or args.interpolated else None

for line in open(args.inputfile, encoding="utf-8"):
    scores = {}

    for label in labels:
        if args.unigrams:
            scores[label] = score_unigram(line, unigram_model[label])
        elif args.bigrams:
            scores[label] = score_bigram(line, bigram_model[label], unigram_model[label])
        elif args.smooth:
            scores[label] = score_bigram_smooth(line, bigram_model[label], unigram_model[label], V)
        elif args.interpolated:
            scores[label] = score_interpolated(line, bigram_model[label], unigram_model[label], V)

    predicted_label = max(scores, key=scores.get)
    print(predicted_label)