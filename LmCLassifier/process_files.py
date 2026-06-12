import re
import nltk
from nltk.tokenize import RegexpTokenizer

train_data = []

eval_labels = []
eval_questions = []
processed_questions = []

test_questions = []

tokenizer = RegexpTokenizer(r"_YEAR_|_answer_|<s>|</s>|[a-z0-9]+(?:[-'][a-z0-9]+)*") # Mantém palavras com letras, dígitos, hífen e apóstrofo, além de tokens especiais

def preprocess(text):
    text = text.lower()  # minusculas
    text = re.sub(r'\b\d{4}\b', '_YEAR_', text)  # substitui anos por _YEAR_
    tokens = tokenizer.tokenize(text)
    return " ".join(tokens)

with open("data/train.txt", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            label, question, answer = line.strip().split("\t", 2)

            tokens_processed = preprocess("<s> " + question + " _answer_ " + answer + " </s>")

            train_data.append((label, tokens_processed))

with open("data/eval.txt", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            label, question, answer = line.strip().split("\t", 2)
            eval_labels.append(label)

            text = question + " " + answer
            tokens_processed = preprocess("<s> " + question + " _answer_ " + answer + " </s>")

            eval_questions.append(text)
            processed_questions.append(tokens_processed)

with open("data/test-questions.txt", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            question, answer = line.strip().split("\t", 1)

            tokens_processed = preprocess("<s> " + question + " _answer_ " + answer + " </s>")

            test_questions.append(tokens_processed)


# Escrever ficheiros originais
with open("data/eval-questions.txt", "w+", encoding="utf-8") as f:
    for question in eval_questions:
        f.write(question + "\n")

with open("data/eval-labels.txt", "w+", encoding="utf-8") as f:

    for label in eval_labels:
        f.write(label + "\n")


# Escrever ficheiro train + eval processados
with open("data-processed/train_and_eval.txt", "w+", encoding="utf-8") as f:
    for label, text in train_data + list(zip(eval_labels, processed_questions)):
        f.write(f"{label}\t{text}\n")


# Escrever ficheiros processados
with open("data-processed/train.txt", "w+", encoding="utf-8") as f:
    for label, text in train_data:
        f.write(f"{label}\t{text}\n")

with open("data-processed/eval-questions.txt", "w+", encoding="utf-8") as f:
    for question in processed_questions:
        f.write(question + "\n")

with open("data-processed/test-questions.txt", "w+", encoding="utf-8") as f:
    for question in test_questions:
        f.write(question + "\n")