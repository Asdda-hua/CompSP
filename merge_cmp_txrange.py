import os
import json
import random
import time
from glob import glob
from collections import defaultdict
import math
import sys

def safe_load(file_path):
    """Safely loads a JSON file with retries."""
    while True:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"读取文件失败：{file_path}，错误：{e}，10秒后重试...")
            time.sleep(10)

def load_texts_from_question_folder(question_folder_path, text_id_offset=0):
    texts = []
    current_text_id = text_id_offset
    question_folder_name = os.path.basename(question_folder_path)
    file_pattern = os.path.join(question_folder_path, f"Q_r_*_txfilled.json")
    json_files = sorted(glob(file_pattern))

    if not json_files:
        return [], current_text_id

    for file_path in json_files:
        data = safe_load(file_path)
        if not isinstance(data, list):
            continue
        for entry in data:
            if not isinstance(entry, dict):
                continue
            q1_text = entry.get("q1", "")
            txl_val_orig = entry.get("txl")   
            ans_field = entry.get("Ans", "")
            
            try:
                totQA_val = float(len(ans_field))
            except TypeError:
                continue

            original_entry_question_id = entry.get("questionID")
            source_id_for_text = original_entry_question_id if original_entry_question_id is not None else question_folder_name

            if "Error:" in q1_text or "Errno " in q1_text or "Request failed:" in q1_text:
                continue
            if txl_val_orig is None:
                continue
            try:
                txl_val = float(txl_val_orig)
                if totQA_val == 0:
                    continue
            except (ValueError, TypeError):
                continue
            ratio = txl_val / totQA_val
            texts.append({
                "id": current_text_id, "q1": q1_text.strip(),
                "txl_value": txl_val, "totQA_value": totQA_val, "ratio_value": ratio,
                "source_question_id": source_id_for_text
            })
            current_text_id += 1
    return texts, current_text_id

def check_folder_validity(folder_path, folder_name):
    ID = int(folder_name.split('_')[-1])
    if ID >= 80:
        return False
    pattern = os.path.join(folder_path, f"Q_r_*_txfilled.json")
    if glob(pattern):
        return True
    return False

def select_valid_question_folders(candidate_pool, num_to_select, base_path,   set_description): 
    valid_folders = []
    shuffled_candidates = random.sample(list(candidate_pool), len(candidate_pool))
    attempted_candidates_for_log = []
    while len(valid_folders) < num_to_select and shuffled_candidates:
        candidate_folder_name = shuffled_candidates.pop(0)
        attempted_candidates_for_log.append(candidate_folder_name)
        candidate_folder_path = os.path.join(base_path, candidate_folder_name)
        if check_folder_validity(candidate_folder_path, candidate_folder_name):
            valid_folders.append(candidate_folder_name)
    if len(valid_folders) < num_to_select:
        print(f"  警告: 无法为 {set_description} 找到足够的 ({num_to_select}) 有效问题文件夹。目标 {num_to_select}, 找到 {len(valid_folders)}。已尝试的前10个: {attempted_candidates_for_log[:10]}...")
    return valid_folders

def get_ratio_bin(ratio_value, num_bins=11):
    clamped_ratio = max(0.0, min(1.0, ratio_value))
    bin_index = int(round(clamped_ratio * (num_bins - 1)))
    return bin_index

def generate_pairs_for_set(question_folders_list, base_data_path, pairs_per_question_target, set_type_name, rx, num=0, global_text_id_start_offset=0):
    all_pairs_for_set_with_meta = []
    running_text_id_offset = global_text_id_start_offset
    max_sampling_attempts_per_pair = 1000

    print(f"\n为 {set_type_name} (共 {len(question_folders_list)} 个有效问题) 生成配对，每个问题目标 {pairs_per_question_target} 对:")
    if num > 0:
        print(f"  (注意: 每个问题内部仅使用前 {num} 条有效文本进行配对)")


    for q_folder_name in question_folders_list:
        question_folder_path = os.path.join(base_data_path, q_folder_name)
        texts_for_this_q, temp_text_id_offset = load_texts_from_question_folder(question_folder_path, running_text_id_offset)
        running_text_id_offset = temp_text_id_offset

        if num is not None and num > 0:
            original_count = len(texts_for_this_q)
            if original_count > num:
                texts_for_this_q = texts_for_this_q[:num]
                print(f"  问题 {q_folder_name}: 已将有效文本从 {original_count} 条限制为前 {len(texts_for_this_q)} 条 (根据 num={num}) 用于配对。")

        if len(texts_for_this_q) < 2:
            if pairs_per_question_target > 0:
                print(f"  问题 {q_folder_name}: 有效文本少于2条 ({len(texts_for_this_q)})，无法生成配对。")
            continue

        num_pairs_generated_for_this_q = 0
        
        for _ in range(pairs_per_question_target):
            selected_item_i, selected_item_j = None, None
            for attempt in range(max_sampling_attempts_per_pair):
                temp_item_i = random.choice(texts_for_this_q)
                temp_item_j = random.choice(texts_for_this_q)

                if temp_item_i['id'] == temp_item_j['id']:
                    continue
                
                if abs(temp_item_i['ratio_value'] - temp_item_j['ratio_value']) >= rx:
                    selected_item_i, selected_item_j = temp_item_i, temp_item_j
                    break
            
            if selected_item_i and selected_item_j:
                ratio_i = selected_item_i['ratio_value']
                ratio_j = selected_item_j['ratio_value']
                
                formatted_text = f"""Text A: "{selected_item_i['q1']}"
---
Text B: "{selected_item_j['q1']}"
"""
                all_pairs_for_set_with_meta.append({
                    "text": formatted_text, # Using the new format
                    "label": 1 if ratio_i > ratio_j else 0,
                    "q1_ratio": ratio_i, "q2_ratio": ratio_j,
                    "q1_questionID": selected_item_i['source_question_id'],
                    "q2_questionID": selected_item_j['source_question_id'],
                })
                num_pairs_generated_for_this_q += 1
        
        print(f"  问题 {q_folder_name}: 目标 {pairs_per_question_target} 对, 实际生成 {num_pairs_generated_for_this_q} 对。")

    actual_total_pairs = len(all_pairs_for_set_with_meta)
    print(f" {set_type_name} 总共生成了 {actual_total_pairs} 对原始配对。")

    random.shuffle(all_pairs_for_set_with_meta)
    
    return all_pairs_for_set_with_meta, running_text_id_offset


def print_distribution_summary(file_paths):
    """Reads generated files and prints a distribution summary of q1_ratio and q2_ratio."""
    if not file_paths:
        print("\n没有可供分析分布的文件。")
        return
        
    print("\n--- Ratio 分布总结 ---")
    num_bins = 11
    distribution_counts = defaultdict(int)
    total_pairs = 0

    for file_path in file_paths:
        if not os.path.exists(file_path):
            continue
        data = safe_load(file_path)
        for pair in data:
            q1_ratio = pair.get('q1_ratio')
            q2_ratio = pair.get('q2_ratio')
            if q1_ratio is not None and q2_ratio is not None:
                bin1 = get_ratio_bin(q1_ratio, num_bins)
                bin2 = get_ratio_bin(q2_ratio, num_bins)
                distribution_counts[(bin1, bin2)] += 1
                total_pairs += 1

    if total_pairs == 0:
        print("所有文件中均未找到有效的配对数据进行分析。")
        return

    print(f"分析了 {len(file_paths)} 个文件中的 {total_pairs} 个配对。")
    print("q1_ratio (行) vs q2_ratio (列) 的 bin 分布计数 (0-10):")
    
    header = "q1\\q2 |" + "".join([f"{i:>5}" for i in range(num_bins)])
    print(header)
    print("-" * len(header))
    
    for i in range(num_bins):
        row_str = f"  {i:<2}   |"
        for j in range(num_bins):
            row_str += f"{distribution_counts[(i, j)]:>5}"
        print(row_str)
    print("-----------------------------\n")

def main():
    random.seed(42)

    NUM_TRAIN_QUESTIONS = 60
    NUM_TEST_QUESTIONS = 20   #80 - NUM_TRAIN_QUESTIONS
    TRAIN_PAIRS_PER_QUESTION = 500
    TEST_PAIRS_PER_QUESTION = 500
    RX = 0.2
    NUM = 75


    output_base_dir = f"train{NUM_TRAIN_QUESTIONS}_test{NUM_TEST_QUESTIONS}_sets_Q80_num{NUM}_{TRAIN_PAIRS_PER_QUESTION}_txl_ge_{RX}_random" 
    os.makedirs(output_base_dir, exist_ok=True)

    
    configs = [
        {
            "run_name": f"80Q_num{NUM}_train{NUM_TRAIN_QUESTIONS}_test{NUM_TEST_QUESTIONS}_{TRAIN_PAIRS_PER_QUESTION}_txl_ratio_ge_{RX}_random", 
            "user_message": f"80问题，每问前{NUM}条文本配对，使用txl训练，ratio差>={RX}，{NUM_TRAIN_QUESTIONS}问题{TRAIN_PAIRS_PER_QUESTION}条训练，{NUM_TEST_QUESTIONS}问题{TEST_PAIRS_PER_QUESTION}条测试",
            "base_data_path": "save",
            "num_train_questions": NUM_TRAIN_QUESTIONS, "num_test_questions": NUM_TEST_QUESTIONS,
            "train_pairs_per_question": TRAIN_PAIRS_PER_QUESTION, "test_pairs_per_question": TEST_PAIRS_PER_QUESTION,
            "rx": RX,
            "num": NUM, # 每个问题使用多少条配对
        },
    ]

    master_question_folder_list = []
    if configs:
        scan_path = configs[0]["base_data_path"] 
        for i in range(100): 
            q_folder = f"Q_{i}"
            if os.path.isdir(os.path.join(scan_path, q_folder)):
                master_question_folder_list.append(q_folder)

    
    if not master_question_folder_list:
        print(f"错误: 在 {configs[0]['base_data_path'] if configs else 'configured base path'} 中没有找到有效的 Q_X 问题文件夹。")
        return

    print(f"发现 {len(master_question_folder_list)} 个主要问题文件夹。")
    initial_global_text_id = 0

    output_config_train_lines = []
    output_config_test_lines = []
    output_config_message_lines = []
    generated_files_for_summary = []

    for config_idx, config in enumerate(configs):
        run_name = config['run_name']
        base_path = config['base_data_path']
        k = config["num_train_questions"]
        t = config["num_test_questions"]
        m = config["train_pairs_per_question"]
        c = config["test_pairs_per_question"]
        rx = config.get("rx", 0.0) # Use .get for safety
        num = config.get("num", 0) # --- MODIFICATION 3: Get 'num' from config ---

        print(f"\n--- 正在处理配置 {config_idx+1}/{len(configs)}: {run_name} (k={k}, t={t}, m={m}, c={c}, rx={rx}, num={num}) ---")
        
        current_config_train_path = None
        current_config_test_path = None
        config_skipped_generation = False 

        available_q_folder_pool = list(master_question_folder_list)
        
        train_q_folders = select_valid_question_folders(
            available_q_folder_pool, k, base_path, f"{run_name} Train"
        )
        if len(train_q_folders) < k:
            print(f"  错误: 无法为 {run_name} 获取足够的 ({k}) 有效训练问题文件夹。跳过此配置的生成。")
            config_skipped_generation = True
        
        if not config_skipped_generation:
            for folder_to_remove in train_q_folders: 
                if folder_to_remove in available_q_folder_pool:
                    available_q_folder_pool.remove(folder_to_remove)
            
            test_q_folders = []
            can_generate_test = True 
            if t > 0 : 
                test_q_folders = select_valid_question_folders(
                    available_q_folder_pool, t, base_path, f"{run_name} Test"
                )
                if len(test_q_folders) < t:
                    print(f"  警告: 无法为 {run_name} 获取足够的 ({t}) 有效测试问题文件夹。将不生成测试集。")
                    can_generate_test = False 
            
            print(f"  为 {run_name} 选择的有效训练问题文件夹: {len(train_q_folders)} 个")
            print(f"  为 {run_name} 选择的有效测试问题文件夹: {len(test_q_folders)} 个 (目标 {t} 个)")

            train_set_pairs, text_id_after_train = [], initial_global_text_id
            if k > 0 and m > 0: 
                train_set_pairs, text_id_after_train = generate_pairs_for_set(
                    question_folders_list=train_q_folders, base_data_path=base_path,
                    pairs_per_question_target=m, set_type_name=f"{run_name} Train",
                    global_text_id_start_offset=initial_global_text_id, rx=rx, num=num # <-- Pass num
                )
            
            actual_train_pairs_count = len(train_set_pairs)
            if actual_train_pairs_count > 0:
                train_file_name = f"{run_name}_k{k}_m{m}_train_{actual_train_pairs_count}pairs.json"
                current_config_train_path = os.path.join(output_base_dir, train_file_name)
                with open(current_config_train_path, 'w', encoding='utf-8') as f:
                    json.dump(train_set_pairs, f, indent=2, ensure_ascii=False)
                print(f"    已保存训练集到 {current_config_train_path}")
                generated_files_for_summary.append(current_config_train_path)

            test_set_pairs, _ = [], text_id_after_train 
            if t > 0 and c > 0 and can_generate_test and len(test_q_folders) == t:
                test_set_pairs, _ = generate_pairs_for_set(
                    question_folders_list=test_q_folders, base_data_path=base_path,
                    pairs_per_question_target=c, set_type_name=f"{run_name} Test",
                    global_text_id_start_offset=text_id_after_train, rx=rx, num=num # <-- Pass num
                )

            actual_test_pairs_count = len(test_set_pairs)
            if actual_test_pairs_count > 0:
                test_file_name = f"{run_name}_t{t}_c{c}_test_{actual_test_pairs_count}pairs.json"
                current_config_test_path = os.path.join(output_base_dir, test_file_name)
                with open(current_config_test_path, 'w', encoding='utf-8') as f:
                    json.dump(test_set_pairs, f, indent=2, ensure_ascii=False)
                print(f"    已保存测试集到 {current_config_test_path}")
                generated_files_for_summary.append(current_config_test_path)
        
        train_path_str = f'"{current_config_train_path}"' if current_config_train_path else '""'
        output_config_train_lines.append(train_path_str)
        test_path_str = f'"{current_config_test_path}"' if current_config_test_path else '""'
        output_config_test_lines.append(test_path_str)
        
        user_msg = config.get("user_message")
        if user_msg: message = user_msg
        else: message = f"{run_name} (k={k},m={m}; t={t},c={c})"
        
        if config_skipped_generation: message += " [GENERATION SKIPPED]"
        elif len(train_q_folders) < k or (t > 0 and can_generate_test and len(test_q_folders) < t): 
            message += " [PARTIAL - INSUFFICIENT FOLDERS]"
        output_config_message_lines.append(f'"{message}"')
            
    print(f"\n所有配置处理完毕。输出文件保存在目录: {output_base_dir}")

    print("\n# --- Dynamically Generated Configuration Output (for current run) ---")
    if output_config_train_lines:
        join_str_common = ",\n                  " 
        print(f"DATA_TRAIN = [{join_str_common.join(output_config_train_lines)}\n                ]")
        print(f"DATA_TEST = [{join_str_common.join(output_config_test_lines)}\n               ]")
        print(f"MESSAGE = [{join_str_common.join(output_config_message_lines)}\n             ]")
    else:
        print("没有为任何配置生成文件或处理配置，因此不输出 DATA_TRAIN, DATA_TEST, MESSAGE。")
    print("# --- End Dynamically Generated Configuration Output ---")

    print_distribution_summary(generated_files_for_summary)

if __name__ == "__main__":
    main()