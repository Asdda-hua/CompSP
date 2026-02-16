from prompt import Prompt as pt
import asyncio
import aiohttp
from tqdm import tqdm
import pandas as pd
import json
import re
import function as fc
from datetime import datetime
import os
import os
os.environ["MKL_THREADING_LAYER"] = "GNU"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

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

range_start = config.get("num_start")
if range_start is None:
    raise ValueError("num_start not found in config.json")

range_end = config.get("num_end")
if range_end is None:
    raise ValueError("num_end not found in config.json")

totQA = config.get("totQA")
if totQA is None:
    raise ValueError("totQA not found in config.json")

questionID = config.get("questionID")
if questionID is None:
    raise ValueError("questionID not found in config.json")

model_id = config.get("model_id")
if model_id is None:
    raise ValueError("model_id not found in config.json")

from openai import OpenAI
import asyncio

# 异步调用 OpenAI API
async def chat_with_gpt(prompt, model, length=2048, api_key=None, base_url=None):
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
    }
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


with open(f'{path}data/data.txt', 'r', encoding='utf-8') as f:
    data = f.readlines()


async def fill_q0(json_data,api_key, base_url):
    tasks = []
    for entry in json_data:
        target = entry['question']
        prompt = pt.template1.replace('QUESTION', target) 
        entry["q0"]=prompt
        tasks.append(chat_with_gpt(prompt, model='gpt-3.5-turbo-0125', length=80, api_key=api_key, base_url=base_url))

    results = await asyncio.gather(*tasks)

    for entry, a0 in zip(json_data, results):
        entry["a0"] = a0
        entry["q1"] = re.sub('TITLE',a0,pt.template2)
    return json_data

async def main():
    
    print("Starting : ",fc.getTime())
    range_start=000
    range_end=400
    for questionID in range(101,200):
        
        tot= (range_end-range_start)//100
        for i in range(tot):
            
            num_start=range_start+i*100
            num_end=range_start+(i+1)*100
            print("processing : range",num_start,"~",num_end,"tot:",i+1,"/",tot)
            json_data = [
                {
                    "questionID": questionID,
                    "question": data[questionID].strip(),
                    "round": i + 1,
                    "totQA": totQA,
                    "Ans": [],
                    "q0": "",
                    "a0": "",
                    "q1": "",
                    "txl": 0,
                    "tx": 0,
                }
                for i in range(num_start, num_end)
            ]
            await fill_q0(json_data,api_key, base_url)
            
            output_file_path = f'{path}save/Q_save/Q_{questionID}_{num_start}_{num_end}_q1only.json'
            with open(output_file_path, 'w', encoding='utf-8') as file:
                json.dump(json_data, file, ensure_ascii=False, indent=4)
            write(f"JSON data updated and saved to {output_file_path}")  
        
        
    print("ending: ",fc.getTime())

# 运行异步主任务
if __name__ == "__main__":
    asyncio.run(main())
