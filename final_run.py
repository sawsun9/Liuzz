import openai
from utils import dispatch_openai_api_requests, return_args, save_json, read_json, get_latest_file, get_log_path
from data_prepare import data_prepare, data_prepare_split
from prompts import role_str_demo_prepare, demos_descri, demos_descri_hint, demos_descri_x
from tqdm import tqdm
import json
import sys
import os
import re 


log_file = get_log_path()
print(f"【日志自动保存到】：{log_file}")
sys.stdout = open(log_file, "w", encoding="utf-8")

config = return_args()

target_dict = {'line':0, 'scatter':1, 'bar':2, 'box':3}
target_dict_right = {'line':[], 'scatter':[], 'bar':[], 'box':[]}



summary_file = get_latest_file("final_summary_save_dict_") 


def get_latest_use_file_path():
    import glob
    files = glob.glob("output/final_dip_hint_*_use.json")
    if not files: return None
    return max(files, key=os.path.getctime)

demo_prepare_file = get_latest_use_file_path()



sim_file = "./output/final_sim_dict_rag_alpha085_2024_deepseek_2024_2025-12-09.json"

print(f"Loading Summary: {summary_file}")
print(f"Loading Demo Use: {demo_prepare_file}")
print(f"Loading Sim Dict: {sim_file}")

summary_save_dict = read_json(summary_file)
demo_prepare_dict = read_json(demo_prepare_file)
sim_dict = read_json(sim_file)


demo_data_list, test_data_list, selected_keys = data_prepare_split(config['seed'])


exclude_keywords = ['line', 'scatter', 'bar', 'box', 'trace_type', 'chart_type', 'type', 'chart', 'fid']
selected_keys = [k for k in selected_keys if k.lower() not in exclude_keywords]
print(f"最终使用的特征数量: {len(selected_keys)}")

return_re = {'line':0, 'scatter':0, 'bar':0, 'box':0}
return_wrong = {'line':0, 'scatter':0, 'bar':0, 'box':0}
final_results = [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]]
d_is=[]

prompt_list = []
count = 0
total = 0

test_data_list = test_data_list[:]


print("正在构建 Prompts...")
for d_i, data_elem in enumerate(test_data_list[:]):
    total += 1

    target = data_elem.get('trace_type') or data_elem.get('chart_type')
    if not target: continue
    target = target.lower().strip()
    if 'line' in target: target_key = 'line'
    elif 'scatter' in target: target_key = 'scatter'
    elif 'bar' in target: target_key = 'bar'
    elif 'box' in target: target_key = 'box'
    else: continue

    fid = data_elem['fid']
    elem_fe_de = summary_save_dict[fid] 


    if fid not in sim_dict or len(sim_dict[fid]) == 0:
        near_ids = [] 
    else:
        near_ids = sim_dict[fid][:5] 

    demos_str = ''
    break_n = 5 
    countx = 0
    
    for demo_elem_id in near_ids:

        if str(demo_elem_id) in demo_prepare_dict:
            demo_elem = demo_prepare_dict[str(demo_elem_id)]
            demos_str += demo_elem[0].format(demo_elem[1]) + "\n" + demo_elem[2] + "\n\n\n"
            countx += 1
            if countx >= break_n:
                break
    

    messages=[{"role": "system", "content": role_str_demo_prepare}]

    data_f_prompt = demos_str + demos_descri_x.format(elem_fe_de)
    messages.append({"role": "user", "content": data_f_prompt})
    prompt_list.append(messages)

print (f"发送请求数: {len(prompt_list)}")

openai_responses = dispatch_openai_api_requests(prompt_list, len(prompt_list), api_batch=int(config['api_batch']), api_model_name="deepseek-reasoner")


for d_i, data_elem in tqdm(enumerate(test_data_list[:])): 
    target = data_elem['trace_type'] 
    fid = data_elem['fid']
    
    openai_response = openai_responses[d_i]
    response = openai_response['choices'][0]['message']['content']
    predctions = response

    start_index = predctions.find('{')
    end_index = predctions.find('}') + 1
    json_str = predctions[start_index:end_index]
    
    fallback_json = {'line chart':0.25, 'scatter plot':0.25, 'bar chart':0.25, 'box plot':0.25}
    
    try:
        predctions_json = json.loads(json_str)

        cleaned_json = {}
        for k, v in predctions_json.items():
            key_lower = k.lower()
            std_key = None
            if 'line' in key_lower: std_key = 'line chart'
            elif 'scatter' in key_lower: std_key = 'scatter plot'
            elif 'bar' in key_lower: std_key = 'bar chart'
            elif 'box' in key_lower: std_key = 'box plot'
            
            if std_key:
                try:
                    score = float(v)
                except ValueError:
                    match = re.search(r"0\.\d+|1\.0|1|0", str(v))
                    score = float(match.group()) if match else 0.0
                cleaned_json[std_key] = score
        

        for k in ['line chart', 'scatter plot', 'bar chart', 'box plot']:
            if k not in cleaned_json: cleaned_json[k] = 0.0
        predctions_json = cleaned_json

    except:
        predctions_json = fallback_json

    print (f'FID: {fid} | GT: {target} | Pred: {predctions_json}')


    try:
        pred_answer = list(sorted(predctions_json.items(), key=lambda x: float(x[-1])))[-2:]
    except:
        pred_answer = list(sorted(fallback_json.items(), key=lambda x: x[1]))[-2:]

    pred_answer_str = "; ".join([elemxx[0] for elemxx in pred_answer])
    

    true_false = 0
    if target.strip().lower() in pred_answer_str.strip().lower():
        ans_f = 'correct'
        true_false = 1
        count += 1
    else:
        ans_f = 'incorrect'

    if true_false == 1:
        target_dict_right[target.strip().lower()].append(fid)
        return_re[target] += 1
        d_is.append(d_i)


    top1_pred = pred_answer[1][0].lower() 
    target_idx = target_dict.get(target.strip().lower().split(' ')[0]) 
    
    if target_idx is not None:
        if "line" in top1_pred: final_results[target_idx][0] += 1
        if "scatter" in top1_pred: final_results[target_idx][1] += 1
        if "bar" in top1_pred: final_results[target_idx][2] += 1
        if "box" in top1_pred: final_results[target_idx][3] += 1

    print (f"Current Confusion Matrix: {final_results}")
    print (f'Running Hit Ratio: {count}/{d_i+1} = {count*1.0/(d_i+1):.4f}\n')