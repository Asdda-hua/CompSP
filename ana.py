import os
import json
import random
import time
from glob import glob
from collections import defaultdict
import math
import sys
import traceback

import torch
import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
import numpy as np
# import sys # 主路径不再使用sys.argv

def safe_load(file_path):
    while True:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"读取文件失败：{file_path}，错误：{e}，10秒后重试...")
            time.sleep(10)

def get_ratio_bin(ratio_value, num_bins=11):
    clamped_ratio = max(0.0, min(1.0, ratio_value)) 
    bin_index = int(round(clamped_ratio * (num_bins - 1)))
    return bin_index

def predict_batch(texts, model, tokenizer, device, max_length=512):
    if not texts:
        return []
    
    if tokenizer.pad_token_id is None:
        raise ValueError("CRITICAL: tokenizer.pad_token_id 在 predict_batch 中为 None。请检查模型和tokenizer加载过程。")

    inputs = tokenizer(
        texts, 
        return_tensors="pt", 
        truncation=True, 
        padding="longest", 
        max_length=max_length
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predicted_classes = torch.argmax(logits, dim=-1).cpu().tolist()
    return predicted_classes

def print_input_data_distribution_summary(data_items_for_summary, source_file_name):
    if not data_items_for_summary:
        print(f"\n文件 {source_file_name} 中没有数据可供分析分布。")
        return
        
    print(f"\n--- 文件 {source_file_name} 的输入数据 Ratio 分布总结 ---")
    num_bins = 11
    distribution_counts = defaultdict(int)
    total_pairs_analyzed = 0
    
    for pair in data_items_for_summary:
        q1_ratio = pair.get('q1_ratio')
        q2_ratio = pair.get('q2_ratio')
        if q1_ratio is not None and q2_ratio is not None:
            bin1 = get_ratio_bin(q1_ratio, num_bins)
            bin2 = get_ratio_bin(q2_ratio, num_bins)
            distribution_counts[(bin1, bin2)] += 1
            total_pairs_analyzed += 1

    if total_pairs_analyzed == 0:
        print(f"文件 {source_file_name} 中未找到有效的 (q1_ratio, q2_ratio) 配对数据进行分析。")
        return

    print(f"分析了 {source_file_name} 中的 {total_pairs_analyzed} 个配对。")
    print(f"q1_ratio (行) vs q2_ratio (列) 的 bin 分布计数 (0-{num_bins-1}):")
    
    header = "q1\\q2 |" + "".join([f"{i:>5}" for i in range(num_bins)])
    print(header)
    print("-" * len(header))
    
    for i in range(num_bins):
        row_str = f"  {i:<2}  |"
        for j in range(num_bins):
            row_str += f"{distribution_counts[(i, j)]:>5}"
        print(row_str)
    print("-----------------------------\n")


import sys


def main():
    # --- 配置区 START ---
    if len(sys.argv) < 5:
        print("用法: python ana.py <CUDA_DEVICE_ID> <TARGET_MODEL_PATH> <TARGET_DATA_FILE_PATH> <BASE_MODEL_PATH>")
        print("示例: python ana.py 0 /path/to/model /path/to/data.json falcon-7B")
        return

    CUDA_DEVICE = sys.argv[1]
    TARGET_MODEL_PATH = sys.argv[2]
    TARGET_DATA_FILE_PATH = sys.argv[3]
    BASE_MODEL_PATH_ARG = sys.argv[4]

    if BASE_MODEL_PATH_ARG == "llama3-8B":
        BASE_MODEL_PATH = "model/llama-3.1-8B/Llama-3.1-8B" 
    else:
        # 如果提供了直接路径，则使用它
        BASE_MODEL_PATH = BASE_MODEL_PATH_ARG
    # --- 配置区 END ---
    
    print("base model path:", BASE_MODEL_PATH)
    os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_DEVICE

    print(f"CUDA 设备: {CUDA_DEVICE}")
    print(f"测试模型路径 (Adapter父目录): {TARGET_MODEL_PATH}")
    print(f"基础模型路径: {BASE_MODEL_PATH}")
    print(f"测试数据文件: {TARGET_DATA_FILE_PATH}")

    model = None
    tokenizer = None
    try:
        tokenizer_path = os.path.join(TARGET_MODEL_PATH, "tokenizer")
        if not os.path.isdir(tokenizer_path):
            print(f"警告: Tokenizer 路径 '{tokenizer_path}' 不是一个有效目录。尝试直接使用 '{TARGET_MODEL_PATH}' 作为 tokenizer 路径。")
            tokenizer_path = TARGET_MODEL_PATH
            if not os.path.isdir(tokenizer_path):
                print(f"错误: Tokenizer 路径 '{tokenizer_path}' 也不是一个有效目录。请检查路径。")
                return

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        print(f"Tokenizer 从 '{tokenizer_path}' 加载完毕。")

        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                print("Tokenizer 没有 pad_token，将使用 eos_token 作为 pad_token。")
                tokenizer.pad_token = tokenizer.eos_token
            else:
                print("警告: Tokenizer 没有 pad_token 或 eos_token。添加新的 '[PAD]' token。")
                tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        
        if tokenizer.pad_token_id is None and tokenizer.pad_token is not None:
            tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
        
        if tokenizer.pad_token_id is None:
            print("错误: 无法设置有效的 tokenizer.pad_token_id。请检查tokenizer配置。")
            return
        
        print(f"最终 Tokenizer Pad Token: '{tokenizer.pad_token}', ID: {tokenizer.pad_token_id}, Tokenizer Vocab Size: {len(tokenizer)}")

        print("正在加载基础模型...")
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL_PATH,
            num_labels=2,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True  # <-- 为 Falcon 等模型添加此项
        )
        print(f"基础模型已使用 AutoClass 成功加载。模型类型: {model.config.model_type}")
        print(f"模型原始 vocab_size: {model.config.vocab_size}")

        if model.get_input_embeddings().weight.size(0) != len(tokenizer):
            print(f"调整模型 Token Embeddings 大小从 {model.get_input_embeddings().weight.size(0)} 到 {len(tokenizer)} 以匹配 Tokenizer。")
            model.resize_token_embeddings(len(tokenizer))
            print(f"调整后模型的 vocab_size: {model.config.vocab_size}")
        
        if model.config.pad_token_id != tokenizer.pad_token_id:
            print(f"更新模型配置的 pad_token_id 从 {model.config.pad_token_id} 为 {tokenizer.pad_token_id}")
            model.config.pad_token_id = tokenizer.pad_token_id

        lora_adapter_path = os.path.join(TARGET_MODEL_PATH, "lora")
        if os.path.exists(lora_adapter_path) and os.path.isdir(lora_adapter_path):
            model = PeftModel.from_pretrained(model, lora_adapter_path)
            print("LoRA adapter 加载完毕。")
            model = model.merge_and_unload()
            print("LoRA adapter 已合并。")
        else:
            print(f"通知: LoRA adapter 路径 '{lora_adapter_path}' 未找到或不是目录。")

    except Exception as e:
        print(f"加载模型或tokenizer时出错: {e}")
        import traceback
        traceback.print_exc()
        return

    try:
        device = next(model.parameters()).device
    except Exception:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model.eval() 
    
    try:
        final_model_device = next(model.parameters()).device
        print(f"模型已准备好在设备: {final_model_device} 上进行评估")
    except Exception: 
        print(f"模型设备可能由 device_map 管理，或在 CPU 上。尝试在 {device} 上运行。")

    input_file_path = TARGET_DATA_FILE_PATH
    
    input_dir = os.path.dirname(input_file_path)
    if not input_dir: input_dir = "."
    input_filename_base, _ = os.path.splitext(os.path.basename(input_file_path))
    output_detail_file_path = os.path.join(input_dir, f"{input_filename_base}_accuracy_details.txt")

    if not os.path.exists(input_file_path):
        print(f"错误: 输入文件 '{input_file_path}' 不存在。")
        return

    print(f"\n正在处理文件: {input_file_path}")
    try:
        data_items = safe_load(input_file_path)
    except Exception as e:
        print(f"加载文件 {input_file_path} 时出错: {e}")
        return

    if not data_items:
        print(f"文件 {input_file_path} 为空，跳过。")
        return

    all_texts, all_true_labels, all_q1_ratios, all_q2_ratios = [], [], [], []
    for item in data_items:
        if isinstance(item, dict) and \
           all(k in item for k in ["text", "label", "q1_ratio", "q2_ratio"]):
            all_texts.append(item["text"])
            all_true_labels.append(item["label"])
            all_q1_ratios.append(item["q1_ratio"])
            all_q2_ratios.append(item["q2_ratio"])
        else:
            print(f"警告: 数据项 {str(item)[:100]}... 缺少必要的字段 (text, label, q1_ratio, q2_ratio)，已跳过。")

    if not all_texts:
        print(f"文件中没有找到包含所有必需字段的有效数据项。")
        return

    print_input_data_distribution_summary(data_items, os.path.basename(input_file_path))

    all_predicted_labels = []
    batch_size = 8 
    print(f"开始预测，批量大小: {batch_size}")
    for batch_start in tqdm.tqdm(range(0, len(all_texts), batch_size), desc=f"预测 {os.path.basename(input_file_path)}", leave=False):
        batch_texts = all_texts[batch_start : batch_start + batch_size]
        try:
            predictions = predict_batch(batch_texts, model, tokenizer, device) 
            all_predicted_labels.extend(predictions)
        except Exception as e:
            print(f"批量预测时出错 (起始索引 {batch_start}): {e}")
            all_predicted_labels.extend([-1] * len(batch_texts)) 

    valid_indices = [i for i, label in enumerate(all_predicted_labels) if label != -1]
    
    if not valid_indices:
        print("错误：所有预测均失败，无法计算准确率指标。")
        with open(output_detail_file_path, "w", encoding="utf-8") as f:
            f.write(f"测试信息:\n  输入数据文件: {input_file_path}\n  测试模型路径: {TARGET_MODEL_PATH}\n")
            f.write(f"  总样本数（有效加载）: {len(all_true_labels)}\n  成功预测数: 0\n")
            f.write(f"  错误：所有预测均失败，无法计算准确率指标。\n")
        print(f"简要错误报告已保存到: {output_detail_file_path}")
        return

    filtered_true_labels = [all_true_labels[i] for i in valid_indices]
    filtered_pred_labels = [all_predicted_labels[i] for i in valid_indices]
    filtered_q1_ratios = [all_q1_ratios[i] for i in valid_indices]
    filtered_q2_ratios = [all_q2_ratios[i] for i in valid_indices]

    num_diff_bins = 21 
    diff_accuracy_correct = defaultdict(int)
    diff_accuracy_total = defaultdict(int)

    for true_label, pred_label, q1r, q2r in zip(filtered_true_labels, filtered_pred_labels, filtered_q1_ratios, filtered_q2_ratios):
        diff = q1r - q2r
        clamped_diff = max(-1.0, min(1.0, diff))
        diff_bin = int(round((clamped_diff + 1.0) * ((num_diff_bins - 1) / 2.0)))
        diff_accuracy_total[diff_bin] += 1
        if true_label == pred_label:
            diff_accuracy_correct[diff_bin] += 1
    
    num_ratio_bins = 11
    combo_accuracy_correct = defaultdict(int)
    combo_accuracy_total = defaultdict(int)

    for true_label, pred_label, q1r, q2r in zip(filtered_true_labels, filtered_pred_labels, filtered_q1_ratios, filtered_q2_ratios):
        q1_bin = get_ratio_bin(q1r, num_ratio_bins)
        q2_bin = get_ratio_bin(q2r, num_ratio_bins)
        combo_accuracy_total[(q1_bin, q2_bin)] += 1
        if true_label == pred_label:
            combo_accuracy_correct[(q1_bin, q2_bin)] += 1

    with open(output_detail_file_path, "w", encoding="utf-8") as f:
        f.write(f"测试信息:\n")
        f.write(f"  输入数据文件: {input_file_path}\n")
        f.write(f"  测试模型路径: {TARGET_MODEL_PATH}\n")
        f.write(f"  总样本数（有效加载）: {len(all_true_labels)}\n")
        f.write(f"  成功预测数: {len(filtered_true_labels)}\n")
        
        correct_predictions_sum = sum(1 for tl, pl in zip(filtered_true_labels, filtered_pred_labels) if tl == pl)
        overall_accuracy = correct_predictions_sum / len(filtered_true_labels) if len(filtered_true_labels) > 0 else 0
        f.write(f"  正确预测数 (基于成功预测的): {correct_predictions_sum}\n")
        f.write(f"  整体准确率 (基于成功预测的): {overall_accuracy:.4f}\n\n")

        f.write(f"按 q1_ratio - q2_ratio 差异分桶的准确率 (共 {num_diff_bins} 个桶，差异近似值范围 [-1.0, 1.0]):\n")
        f.write("差异近似值 |  准确率  |  正确数 |  总数\n")
        f.write("------------------------------------------\n")
        sorted_diff_bins = sorted(diff_accuracy_total.keys())
        for diff_bin in sorted_diff_bins:
            approx_diff_val = (diff_bin / ((num_diff_bins - 1) / 2.0)) - 1.0 if num_diff_bins > 1 else 0.0
            total = diff_accuracy_total[diff_bin]
            correct = diff_accuracy_correct[diff_bin]
            acc = correct / total if total > 0 else 0.0
            f.write(f"{approx_diff_val:>10.2f} | {acc:>8.4f} | {correct:>7d} | {total:>5d}\n")
        f.write("\n\n")

        f.write(f"按 (q1_ratio_bin, q2_ratio_bin) 组合的准确率 (每维度 {num_ratio_bins} 个桶, 0-10):\n")
        header = "q1\\q2 |" + "".join([f"{j:>9}" for j in range(num_ratio_bins)]) + " | RowTotalAcc(Count)\n"
        f.write(header)
        f.write("-" * (len(header) + 10) + "\n")
        
        grand_total_correct_combo = 0
        grand_total_samples_combo = 0

        for r1_bin in range(num_ratio_bins):
            row_str = f"  {r1_bin:<2}  |"
            row_correct_sum = 0
            row_total_sum = 0
            for r2_bin in range(num_ratio_bins):
                total = combo_accuracy_total[(r1_bin, r2_bin)]
                correct = combo_accuracy_correct[(r1_bin, r2_bin)]
                acc = correct / total if total > 0 else 0.0
                row_str += f"{acc:>4.2f}({total:>3}) " 
                row_correct_sum += correct
                row_total_sum += total
            row_overall_acc = row_correct_sum / row_total_sum if row_total_sum > 0 else 0.0
            row_str += f"| {row_overall_acc:.2f}({row_total_sum:>4})"
            f.write(row_str + "\n")
            grand_total_correct_combo += row_correct_sum
            grand_total_samples_combo += row_total_sum
        
        f.write("-" * (len(header) + 10) + "\n")
        col_total_str = "ColTot|"
        for r2_bin in range(num_ratio_bins):
            col_correct_sum = 0
            col_total_sum = 0
            for r1_bin in range(num_ratio_bins):
                col_correct_sum += combo_accuracy_correct[(r1_bin, r2_bin)]
                col_total_sum += combo_accuracy_total[(r1_bin, r2_bin)]
            col_overall_acc = col_correct_sum / col_total_sum if col_total_sum > 0 else 0.0
            col_total_str += f"{col_overall_acc:>4.2f}({col_total_sum:>3}) "
        
        grand_overall_acc_check_combo = grand_total_correct_combo / grand_total_samples_combo if grand_total_samples_combo > 0 else 0.0
        col_total_str += f"| {grand_overall_acc_check_combo:.2f}({grand_total_samples_combo:>4})"
        f.write(col_total_str + "\n")

    
    with open("out.log", "a", encoding="utf-8") as f_out:
        print(f"详细准确率已保存到: {output_detail_file_path}")
   
    print(f"详细准确率已保存到: {output_detail_file_path}")


    output_config_train_lines = []
    output_config_test_lines = []
    output_config_message_lines = []
    generated_files_for_summary = []
    output_config_train_lines.append(f'"{TARGET_DATA_FILE_PATH}"')
    output_config_test_lines.append('""') 
    
    message = f"Evaluation for {os.path.basename(TARGET_DATA_FILE_PATH)} with model {os.path.basename(TARGET_MODEL_PATH)}"
    output_config_message_lines.append(f'"{message}"')
    
    print("\n# --- Dynamically Generated Configuration Output (for this run) ---")
    if output_config_train_lines:
        join_str_common = ",\n              " 
        print(f"DATA_TRAIN = [{join_str_common.join(output_config_train_lines)}\n             ]")
        print(f"DATA_TEST = [{join_str_common.join(output_config_test_lines)}\n            ]")
        print(f"MESSAGE = [{join_str_common.join(output_config_message_lines)}\n          ]")
    else:
        print("没有处理文件，因此不输出 DATA_TRAIN, DATA_TEST, MESSAGE。")
    print("# --- End Dynamically Generated Configuration Output ---")
    print("\n所有处理完毕。")

if __name__ == "__main__":
    main()
