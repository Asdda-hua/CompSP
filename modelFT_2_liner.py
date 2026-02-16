import datasets
from transformers import Trainer, TrainingArguments, AutoModelForSequenceClassification, AutoTokenizer, \
    DataCollatorWithPadding, AutoModelForCausalLM,AutoModelForMaskedLM,LlamaForSequenceClassification,\
    LlamaTokenizer
from transformers import DataCollatorForLanguageModeling
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from peft import get_peft_model, LoraConfig, TaskType
from trl import SFTTrainer
import sys
import os


CUDA=sys.argv[1]
OUTPUT_PATH=sys.argv[2]
DATA_TRAIN=sys.argv[3]
DATA_TEST=sys.argv[4]
EPOCHS=sys.argv[5]
MESSAGE=sys.argv[6]
print(sys.argv)
##############################################################################################
os.environ["CUDA_VISIBLE_DEVICES"] = CUDA
MODEL_PATH="model/llama-3.1-8B/Llama-3.1-8B"
TOKENIZER_PATH="model/llama-3.1-8B/Llama-3.1-8B"
LOG_PATH="modelFT/llama2-7b-chat-hf/saved_model"
CHECKPOINT_PATH=OUTPUT_PATH+"/checkpoint"

##############################################################################################

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
model = LlamaForSequenceClassification.from_pretrained(MODEL_PATH,use_cache=False, device_map = "auto", num_labels=2) 

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
tokenizer.add_special_tokens({'pad_token':'[PAD]'})
model.resize_token_embeddings(len(tokenizer))
model.config.pad_token_id = tokenizer.pad_token_id


lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,  
    r=16,  
    lora_alpha=64,  
    lora_dropout=0.1,  
    target_modules=["q_proj", "v_proj","k_proj","o_proj","gate_proj","down_proj","up_proj",]  # 
)

model.gradient_checkpointing_enable()
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
model.config.use_cache=False




from datasets import load_dataset


dataset_train = load_dataset("json", data_files=DATA_TRAIN, split='train')
dataset_test = load_dataset("json", data_files=DATA_TEST, split='train')  

def clean_columns(dataset):
    keep_cols = ['text', 'label']
    return dataset.remove_columns([col for col in dataset.column_names if col not in keep_cols])

dataset_train = clean_columns(dataset_train)
dataset_test = clean_columns(dataset_test)


def preprocess_data(example):
    return tokenizer(example['text'], padding='longest', truncation=True, max_length=512)


dataset_train = dataset_train.map(preprocess_data, batched=True)
dataset_test = dataset_test.map(preprocess_data, batched=True)



train_data = dataset_train.shuffle(seed=42)
test_data =dataset_test.shuffle(seed=42)

print("训练数据集字段：", train_data.column_names)
print("数据预处理完成")



training_args = TrainingArguments(
    output_dir=CHECKPOINT_PATH,  # 输出目录 
    num_train_epochs=int(EPOCHS),  # 训练epoch数
    per_device_train_batch_size=16,  # 每个设备上的训练batch size
    logging_dir=LOG_PATH,  # 日志目录
    logging_steps=1000,  # 日志记录步骤
    save_strategy="epoch",#保存checkpoints
    #evaluation_strategy="steps",  # 评估策略为epochs
    evaluation_strategy="epoch",  # 评估策略为每个epoch
    save_total_limit=int(EPOCHS),  # 最多保存的checkpoint数量

)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='macro')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }



trainer = Trainer(
    model=model,  # 要训练的模型
    args=training_args,  # 训练参数
    train_dataset=train_data,  # 训练数据集
    eval_dataset=test_data,  # 训练数据集
    data_collator=data_collator,
    compute_metrics=compute_metrics, 
   
)



# 微调模型

outms=   f"""
********************************************begin******************************************************************************

=== 模型训练信息 ===
生成模型: {MODEL_PATH}
model_path: {OUTPUT_PATH}
备忘录：{MESSAGE}
使用数据集: {DATA_TRAIN}
使用测试集: {DATA_TEST}
训练轮数: {EPOCHS}
"""
print(outms)
import contextlib
import sys
with open("out.log", "a", encoding="utf-8") as f_out:
    with contextlib.redirect_stdout(f_out):
      
       print(outms)
       print("initial_eval_results")
       initial_eval_results = trainer.evaluate()
       print(initial_eval_results)
       trainer.train()



model.save_pretrained(OUTPUT_PATH+"/lora")
tokenizer.save_pretrained(OUTPUT_PATH+"/tokenizer")


