py process_files.py

echo "Tarefa 1 e 2"

py build_counts.py

py lmclassifier.py -unigrams counts data/eval-questions.txt > results/raw/results-unigram.txt
py lmclassifier.py -bigrams counts2 data/eval-questions.txt > results/raw/results-bigram.txt
py lmclassifier.py -smooth counts2 data/eval-questions.txt > results/raw/results-smooth.txt

echo "Unigram"
py evaluate.py -v data/eval-labels.txt results/raw/results-unigram.txt

echo "Bigram"
py evaluate.py -v data/eval-labels.txt results/raw/results-bigram.txt

echo "Bigram Smooth"
py evaluate.py -v data/eval-labels.txt results/raw/results-smooth.txt


echo "Tarefa 3 e 4"

py build_counts.py -preprocess

py lmclassifier.py -unigrams counts data-processed/eval-questions.txt > results/preprocess/results-unigram.txt
py lmclassifier.py -bigrams counts2 data-processed/eval-questions.txt > results/preprocess/results-bigram.txt
py lmclassifier.py -smooth counts2 data-processed/eval-questions.txt > results/preprocess/results-smooth.txt
py llmclassifier.py -zero experiences_llm/questions/llm_questions1.json > results/preprocess/results-zero-shot.txt
py llmclassifier.py -few experiences_llm/questions/llm_questions2.json > results/preprocess/results-few-shot.txt

echo "Unigram"
py evaluate.py -v data/eval-labels.txt results/preprocess/results-unigram.txt

echo "Bigram"
py evaluate.py -v data/eval-labels.txt results/preprocess/results-bigram.txt

echo "Bigram Smooth"
py evaluate.py -v data/eval-labels.txt results/preprocess/results-smooth.txt

echo "LLM Zero-Shot"
py evaluate.py -v experiences_llm/labels/llm_labels1.txt results/preprocess/results-zero-shot.txt

echo "LLM Few-Shot"
py evaluate.py -v experiences_llm/labels/llm_labels2.txt results/preprocess/results-few-shot.txt


echo "Tarefa 6"

py build_counts.py -traineval

py lmclassifier.py -interpolated counts2 data-processed/test-questions.txt > results/test-guess.txt

echo "Resultados guardados em results/test-guess.txt!"