import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)

from datasets import Dataset
import json

#1 -- Cargar Datos.

with open('dataset_carnet_updated.json', 'r', encoding = 'utf-8') as f:
    data = json.load(f)


#2 -- Extracción.

training_data = []
for item in data['training_data']:
    training_data.append({
        'input': item['input_text'],
        'output': item['target_text']
    })

dataset = Dataset.from_list(training_data)

#3 -- Cargar el Modelo.

model_name = "google/mt5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast = False)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

#4 -- Tokenizador de Datos, para separar las palabras.

def tokenizar_data(examples):
    inputs = tokenizer(
        examples['input'],
        max_length = 256, #Cantidad de Tokens.
        truncation = True,
        padding = 'max_length' 
    )

    targets = tokenizer(
        examples ['output'],
        max_length = 256,
        truncation = True,
        padding = 'max_length'

    )

    inputs['labels'] = targets['input_ids']
    return inputs

tokenizar_dataset = dataset.map(tokenizar_data, batched = True)

# 5 -- Train/Validation.

split = tokenizar_dataset.train_test_split(test_size = 0.1, seed = 42) #90% de Entrenamiento y 10% de validación, de 100%.
train_dataset = split['train']
eval_dataset = split['test']

#6 -- Entrenamiento.

training_arg = TrainingArguments(
    output_dir = "./modelo_finetuned",
    num_train_epochs = 3,
    per_device_train_batch_size = 8,
    per_device_eval_batch_size = 8,
    learning_rate = 5e-5,
    warmup_steps = 500, #Subir o bajar Entrenamiento.
    save_steps = 1000,
    eval_steps = 500, #Evaluación cada 500 pasos.
    logging_steps = 100, #Imprime Loggs cada 100 pasos.
    save_total_limit = 2, #Mantiene los últimos dos checkpoints.
    eval_strategy = 'steps', #La estregia va a ser guardado por pasos.
    load_best_model_at_end = True, 
    report_to = "none" #Que no lo suba para que no sea usado x otros. Privado.
)

data_collator = DataCollatorForSeq2Seq(
    tokenizer = tokenizer,
    model = model,
    padding = True
)

trainer = Trainer(
    model = model,
    args = training_arg,
    train_dataset = train_dataset,
    eval_dataset = eval_dataset,
    data_collator = data_collator
)

# 7 -- Entrenar.

trainer.train()

#8 -- Guardar.

trainer.save_model("./modelo_finetunned")
tokenizer.save_pretrained("./modelo_finetuned")