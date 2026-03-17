import pandas as pd
import numpy as np
import json
import os
import glob
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity
from tqdm import tqdm
from utils import get_suffix, return_args, read_json


ALPHA = 0.9 

INPUT_CSV = './dataset/example2_nodiscrization_3.csv'
OUTPUT_DIR = './output'


config = return_args()
seed = config['seed']
suffix = get_suffix()

filename = f"final_sim_dict_rag_alpha09_{seed}_{suffix}.json"   
OUTPUT_JSON = os.path.join(OUTPUT_DIR, filename)

EXCLUDE_COLS = [
    'fid', 'Unnamed: 0', 'chart', 'captions', 'table_data', 
    'label', 'ground_truth', 'id', 'source', 'type', 'chart_type', 'trace_type'
]


def get_latest_file_with_pattern(directory, pattern_str):
    pattern = os.path.join(directory, pattern_str)
    list_of_files = glob.glob(pattern)
    if not list_of_files: return None
    return max(list_of_files, key=os.path.getctime)

def main():
    print(f"🚀 启动 RAG 混合检索系统 (Alpha={ALPHA})...")

    use_file = get_latest_file_with_pattern(OUTPUT_DIR, "final_dip_hint_*_use.json")
    valid_demos = set()
    if use_file:
        print(f"📜 加载白名单: {os.path.basename(use_file)}")
        demo_data = read_json(use_file)
        valid_demos = set(demo_data.keys())
    else:
        print("⚠️ 警告: 未找到白名单文件！")

    summary_file = get_latest_file_with_pattern(".", "final_summary_save_dict_*.json")

    if not summary_file:
        summary_file = get_latest_file_with_pattern(OUTPUT_DIR, "final_summary_save_dict_*.json")
    
    if not summary_file:
        print("❌ 错误: 找不到 Feature Summary 文件，无法进行 RAG 检索！")
        return
    
    print(f"📖 加载文本知识库: {os.path.basename(summary_file)}")
    summary_dict = read_json(summary_file)

    if not os.path.exists(INPUT_CSV):
        print(f"❌ 错误: 找不到 CSV 文件 {INPUT_CSV}")
        return
    df = pd.read_csv(INPUT_CSV)
    fids = df['fid'].astype(str).tolist()

    candidate_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    feature_df = df[candidate_cols].select_dtypes(include=[np.number])
    feature_df = feature_df.dropna(axis=1, how='all').fillna(0)
    X_features = feature_df.values
    
    scaler = StandardScaler()
    X_features_scaled = scaler.fit_transform(X_features)

    corpus = []
    missing_text_count = 0
    for fid in fids:
        if fid in summary_dict:
            corpus.append(summary_dict[fid])
        else:
            corpus.append("")
            missing_text_count += 1
            
    if missing_text_count > 0:
        print(f"⚠️ 警告: 有 {missing_text_count} 条数据缺失文本描述。")

    print("🔤 正在进行 TF-IDF 语义向量化...")
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    X_text = tfidf.fit_transform(corpus)

    print("🧮 计算数值特征相似度 (Math Brain)...")
    sim_matrix_math = cosine_similarity(X_features_scaled)

    print("📖 计算语义文本相似度 (Text Brain)...")
    sim_matrix_text = linear_kernel(X_text, X_text)

    print(f"⚖️ 执行加权融合 (Math * {ALPHA} + Text * {1-ALPHA})...")
    sim_matrix_final = (ALPHA * sim_matrix_math) + ((1 - ALPHA) * sim_matrix_text)

    sim_dict = {}
    print("🔍 正在构建 RAG 检索结果 (Top-20)...")
    
    for i in tqdm(range(len(fids))):
        current_fid = fids[i]
        scores = sim_matrix_final[i]
        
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
        
    print(f"✅ RAG 检索字典已生成: {OUTPUT_JSON}")
    print("下一步: 请在 final_run.py 中更新 sim_file 路径指向此文件。")

if __name__ == "__main__":
    main()