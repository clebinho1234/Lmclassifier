import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, logging

parser = argparse.ArgumentParser()

parser.add_argument("-zero", action="store_true", help="Run zero-shot classification")

parser.add_argument("-few", action="store_true", help="Run few-shot classification")

parser.add_argument("inputfile", help="Path to JSON file with questions")

args = parser.parse_args()

etiquetas = ["GEOGRAPHY", "HISTORY", "MUSIC", "SCIENCE", "LITERATURE"]

def carregar_questoes(ficheiro):
    with open(ficheiro, "r", encoding="utf-8") as f:
        return json.load(f)

questoes = carregar_questoes(args.inputfile)

def build_prompt(question, answer, few_shot_examples=None):
    instructions = (
        f"You are a helpful assistant that classifies Jeopardy questions. "
        f"Given a question and its answer, you will determine the category of the question. "
        f"You must answer with ONLY one of these categories: {', '.join(etiquetas)}.\n\n"
        f"Only respond with a single word - the category label. Do not include any explanations or additional text.\n\n"
    )

    if few_shot_examples:
        instructions += "Learn from these examples:\n\n"
        for ex in few_shot_examples:
            instructions += f"Question: {ex['q']}\nAnswer: {ex['a']}\nCategory: {ex['label']}\n\n"
    
    prompt = instructions + f"Question: {question}\nAnswer: {answer}\nCategory:"
    return prompt

model_name = "microsoft/phi-2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
logging.set_verbosity_error()

def llm_classifier(pergunta, resposta, exemplos_few_shot=None):
    prompt = build_prompt(pergunta, resposta, exemplos_few_shot)
    output = pipe(prompt, max_new_tokens=9, do_sample=False)[0]['generated_text']
    
    prediction = output[len(prompt):].strip().split()[0]  # Pega a primeira palavra após o prompt

    return prediction

if args.zero:
    # zero-shot (sem exemplos)
    for item in questoes:
        prediction = llm_classifier(item['q'], item['a'])
        print(prediction)
elif args.few:
    # few-shot (com exemplos)
    exemplos_treino = carregar_questoes("experiences_llm/train_examples.json")
    for item in questoes:
        prediction = llm_classifier(item['q'], item['a'], exemplos_few_shot=exemplos_treino)
        print(prediction)