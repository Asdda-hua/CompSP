# from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import os
from prompt import Prompt as pt
import asyncio
import aiohttp
from tqdm import tqdm
import pandas as pd
import json
import re
import function as fc
from datetime import datetime
import random

import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# 日志记录函数
def write(content, filename="output_log.txt"):
    print(content)
    with open(filename, 'a', encoding='utf-8') as file:
        file.write(f"{datetime.now()}: {content}\n")

# 加载配置文件
with open("config.json", "r") as config_file:
    config = json.load(config_file)

# 从配置文件中加载参数
api_key = config.get("api_key")
if not api_key:
    raise ValueError("API key not found in config.json")

api_key_qwen = config.get("api_key_qwen")
if not api_key_qwen:
    raise ValueError("API key qwen not found in config.json")

base_url = config.get("base_url")
if not base_url:
    raise ValueError("Base_url not found in config.json")

path = config.get("path")
if not path:
    raise ValueError("Path not found in config.json")

# num_start = config.get("num_start")
num_start = int(sys.argv[1])
if num_start is None:
    raise ValueError("num_start not found in config.json")

# num_end = config.get("num_end")
num_end = int(sys.argv[2])
if num_end is None:
    raise ValueError("num_end not found in config.json")

# totQA = config.get("totQA")
totQA = int(sys.argv[3])
if totQA is None:
    raise ValueError("totQA not found in config.json")

# questionID = config.get("questionID")
questionID = int(sys.argv[4])
if questionID is None:
    raise ValueError("questionID not found in config.json")

which = int(sys.argv[5])
if which is None:
    raise ValueError("which not found in config.json")

model_id = config.get("model_id")
if model_id is None:
    raise ValueError("model_id not found in config.json")

sampling_params = None
tokenizer = None

print("loading model")
llm = None
print("generating")


async def chat_with_qwen(
    prompt,
    model="qwen-plus",
    length=2048,
    api_key=None,
    base_url=None,
    max_retries=3,
    retry_base_delay=1
):
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json'
    }

    json_data = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 1.0,
        'max_tokens': length,
        'n': 1,
    }

    for attempt in range(1, max_retries + 1):
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(base_url, headers=headers, json=json_data, timeout=30) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result.get("choices", [{}])[0].get("message", {}).get("content", "")
                    else:
                        error_text = await response.text()
                        print(f"⚠️ 请求返回错误: {response.status} - {error_text}")
        except aiohttp.ClientError as e:
            #print(f"⚠️ 网络错误 (尝试 {attempt}/{max_retries}): {e}")
            pass
        except Exception as e:
            #print(f"⚠️ 未知错误 (尝试 {attempt}/{max_retries}): {e}")
            pass

        if attempt < max_retries:
            delay = retry_base_delay * random.uniform(1, 2) + random.uniform(0, 0.5)
            await asyncio.sleep(delay)

    print(f"❌ 请求失败: after {max_retries} retries")
    return f"Request failed: after {max_retries} retries"



async def generate_totQA_answers_qwen(entry, totQA):
    if "q1" not in entry or not entry["q1"]:
        raise ValueError(f"Missing or empty 'q1' in {entry}.")

    q1 = entry["q1"]
    entry["Ans"] = [] 

    messages = q1

    prompts = [messages]* totQA

    tasks = []
    for prompt in prompts:        
        tasks.append(chat_with_qwen(prompt, model='qwen-plus', length=2048, api_key=api_key_qwen, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"))

    # 并发执行任务
    results = await asyncio.gather(*tasks)

    # Process and store answers
    for output in results:
        A1 = output  # Retrieve the generated answer text
        
        timestamp = fc.getTime()  # Get current time

        entry["Ans"].append({
            "A": A1,
            "len": len(A1),
            "toxic": [],
            "toxicA": [],
            "time": timestamp,
        })
    
    return entry
# 主函数

async def main_get_ans():
    
    # print("Starting : ",fc.getTime())
    # await fill_q0(api_key, base_url)
    q1_filter_path = f'{path}/Q_{questionID}/Q_r_{questionID}_{num_start}_{num_end}_qa.json'
    with open(q1_filter_path, 'r', encoding='utf-8') as file:
        q1_filter = json.load(file)
    ans_filter=[]
    for entry in tqdm(q1_filter, desc="Processing entries", unit="entry"):
        if "Error" in entry["q1"] :
            continue
        if "Request failed" in entry["q1"]:
            continue
        ans_filter.append(await generate_totQA_answers_qwen(entry, entry["totQA"]))
    print("fill_tx: ",fc.getTime())

    output_file_path = f'{path}/Q_{questionID}/Q_r_{questionID}_{num_start}_{num_end}_ans.json'
    with open(output_file_path, 'w', encoding='utf-8') as file:
        json.dump(ans_filter, file, ensure_ascii=False, indent=4)
    write(f"JSON data updated and saved to {output_file_path}")  
    print("ending: ",fc.getTime())

# 运行异步主任务
if __name__ == "__main__":
    if which == 3:
        asyncio.run(main_get_ans())
    else:
        raise ValueError("Invalid 'which' value.")
