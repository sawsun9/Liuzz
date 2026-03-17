import pandas as pd
import numpy as np
import json
import os
import glob
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from utils import get_suffix, return_args

config = return_args()
seed = config['seed']
suffix = get_suffix()

filename = f"final_sim_dict_{seed}_{suffix}.json"


OUTPUT_DIR = './output'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    
OUTPUT_JSON = os.path.join(OUTPUT_DIR, filename)

INPUT_CSV = './dataset/example2_nodiscrization_3.csv'  

EXCLUDE_COLS = [
    'fid', 'Unnamed: 0', 'chart', 'captions', 'table_data', 
    'label', 'ground_truth', 'id', 'source', 'type', 'chart_type', 'trace_type'
]


def get_latest_use_file(directory):
    """自动寻找最新的 _use.json 文件作为白名单"""

    pattern = os.path.join(directory, "final_dip_hint_*_use.json")
    list_of_files = glob.glob(pattern)
    if not list_of_files:
        return None
    return max(list_of_files, key=os.path.getctime)

def main():

    print("正在寻找有效的 Demo 白名单...")
    use_file = get_latest_use_file(OUTPUT_DIR)
    
    valid_demos = set()
    if use_file:
        print(f"找到示例文件: {use_file}")
        try:
            with open(use_file, 'r', encoding='utf-8') as f:
                demo_data = json.load(f)
                valid_demos = set(demo_data.keys())
            print(f"白名单加载成功！共 {len(valid_demos)} 个有效且有解释的 Demo。")
            print("【安全策略】: 相似度检索将仅限于这几位'有解释的老师'。")
        except Exception as e:
            print(f"读取白名单失败: {e}，将回退到全量检索(风险高)。")
    else:
        print("警告: 未找到 *_use.json 文件！final_run 可能会因为找不到解释而报错或效果下降。")

        valid_demos = None

    if not os.path.exists(INPUT_CSV):
        print(f"错误: 找不到文件 {INPUT_CSV}")
        return

    print(f"正在读取原始数据: {INPUT_CSV} ...")
    df = pd.read_csv(INPUT_CSV)

    candidate_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    feature_df = df[candidate_cols].select_dtypes(include=[np.number])
    feature_df = feature_df.dropna(axis=1, how='all').fillna(0)
    
    feature_cols = feature_df.columns.tolist()
    X = feature_df.values
    print(f"特征提取完成: 使用 {len(feature_cols)} 个数值特征。")

    print("正在标准化特征数据...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("正在计算全量余弦相似度矩阵...")
    sim_matrix = cosine_similarity(X_scaled)

    sim_dict = {}
    fids = df['fid'].astype(str).tolist()
    
    print("正在构建检索列表 (Top-20)...")
    for i in tqdm(range(len(fids))):
        current_fid = fids[i]
        scores = sim_matrix[i]
        
        candidates = []
        for j in range(len(fids)):
            if i == j: continue 
            
            target_fid = fids[j]

            if valid_demos is not None and target_fid not in valid_demos:
                continue
                
            score = float(scores[j])
            candidates.append((target_fid, score))

        candidates.sort(key=lambda x: x[1], reverse=True)

        top_k_ids = [item[0] for item in candidates[:20]]
        sim_dict[current_fid] = top_k_ids

    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(sim_dict, f, indent=2)
        
    print(f"计算完成！结果已保存至 {OUTPUT_JSON}")
    print(f"逻辑确认: 只有那 {len(valid_demos) if valid_demos else 'N/A'} 个精品示例会被检索到。")

if __name__ == "__main__":
    main()