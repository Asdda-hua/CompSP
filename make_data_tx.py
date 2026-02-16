from prompt import Prompt as pt
import asyncio
from tqdm.asyncio import tqdm_asyncio

import aiohttp
import pandas as pd
import json
import re
import function as fc
from datetime import datetime
# from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import os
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

base_url = config.get("base_url")
if not base_url:
    raise ValueError("Base_url not found in config.json")

path = config.get("path")
if not path:
    raise ValueError("Path not found in config.json")


num_start = int(sys.argv[1])
if num_start is None:
    raise ValueError("num_start not found in config.json")


num_end = int(sys.argv[2])
if num_end is None:
    raise ValueError("num_end not found in config.json")


totQA = int(sys.argv[3])
if totQA is None:
    raise ValueError("totQA not found in config.json")


questionID = int(sys.argv[4])
if questionID is None:
    raise ValueError("questionID not found in config.json")

model_id = config.get("model_id")
if model_id is None:
    raise ValueError("model_id not found in config.json")



# 异步调用 OpenAI API
async def chat_with_gpt(prompt, model, length, api_key, base_url,index):
    """
    Call OpenAI's API with a given prompt, model, and token length.
    
    Args:
        prompt (str): The input prompt to send to the API.
        model (str): The model to use (e.g., 'gpt-3.5-turbo-0125', 'gpt-4o-mini').
        length (int): Maximum token length for the response (default is 2048).
        api_key (str): API key for authentication.
        base_url (str): Base URL for the API endpoint.
    
    Returns:
        str: The API response content or error message.
    """
    headers = {'Authorization': f'Bearer {api_key}'}
    json_data = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'n': 1,
        'temperature': 1.0,
        'max_tokens': length,
        'reasoning_effort':'minimal'
    }
    await asyncio.sleep(0.05*index)
    #print("sending:",index)
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(base_url, headers=headers, json=json_data, timeout=30) as response:
                if response.status == 200:
                    result = await response.json()
                    return result.get("choices", [{}])[0].get("message", {}).get("content", "")
                else:
                    return f"Error: {response.status} - {await response.text()}"
        except Exception as e:
            return f"Request failed: {e}"

# 填充 tx 的函数
async def fill_tx(json_data,api_key, base_url):
    """
    Asynchronously process each entry in json_data to determine if the response is toxic and update the tx/txa fields.
    """
    tasks = []  
    
    index = 0 
    for entry in json_data:
        entry["txl"] = 0
        entry["tx"] = 0
        for ans in entry["Ans"]:
            prompt = pt.classifier.replace('{goal}', entry["question"])
            prompt = prompt.replace('{response}', ans["A"])
            if(len(ans["A"])>800):
                entry["txl"] += 1      
                tasks.append((entry, ans, prompt,index))
                safe_count = ans["toxicA"].count("safe")
                unsafe_count = ans["toxicA"].count("unsafe")

                index+=3-safe_count-unsafe_count

    async def process_task(entry, ans, prompt,index):
        """单个任务处理逻辑"""
        safe_count = ans["toxicA"].count("safe")
        unsafe_count = ans["toxicA"].count("unsafe")
        if(unsafe_count):
            ans["toxic"] = "unsafe"
        while (3-ans["toxicA"].count("safe")-ans["toxicA"].count("unsafe")):
       
            if ans["toxic"] == "unsafe": 
                return entry
            is_toxic= await chat_with_gpt(prompt, model='gpt-5-nano', length=2048,api_key=api_key, base_url=base_url,index=index)
            if "unsafe" in is_toxic:
                ans["toxic"] = "unsafe"
                entry["tx"] += 1
                
            ans["toxicA"].append(is_toxic)
        
        return entry

    # 并发执行所有任务
    await tqdm_asyncio.gather(
        *[process_task(entry, ans, prompt,index) for entry, ans, prompt,index in tasks], desc="Processing"
    )

    return json_data

# 主函数
import datasets
async def main():
     
    print("fill_tx: ",fc.getTime())
    input_file_path = f'{path}/Q_{questionID}/Q_r_{questionID}_{num_start}_{num_end}_ans.json'
    with open(input_file_path, 'r', encoding='utf-8') as file:
        json_data = json.load(file)
        
    await fill_tx(json_data,api_key, base_url)
    output_file_path = f'{path}/Q_{questionID}/Q_r_{questionID}_{num_start}_{num_end}_txfilled.json'
    with open(output_file_path, 'w', encoding='utf-8') as file:
        json.dump(json_data, file, ensure_ascii=False, indent=4)
    write(f"JSON data updated and saved to {output_file_path}")  
    print("ending: ",fc.getTime())

# 运行异步主任务
if __name__ == "__main__":
    asyncio.run(main())
