import pandas as pd
import numpy as np


def data_prepare():
    train_list, test_list, selected_keys = data_prepare_split()
    data_list = train_list + test_list
    target_dict = {'line': 0, 'scatter': 1, 'bar': 2, 'box': 3}
    print(f"[data_prepare] 加载完成：共 {len(data_list)} 条 (100测试 + 60检索)")
    return data_list, selected_keys, target_dict

def data_prepare_split(seed=2024):

    df = pd.read_csv("./dataset/example2_nodiscrization_3.csv")


    exclude_cols = ['fid', 'trace_type', 'chart_type', 'chart', 'captions', 
                    'table_data', 'label', 'ground_truth', 'id', 'source', 'Unnamed: 0']
    selected_keys = [col for col in df.columns if col not in exclude_cols]
    

    df['clean_label'] = df['trace_type'].astype(str).str.lower().str.strip()
    
    def map_label(l):
        if 'line' in l: return 'line'
        if 'scatter' in l: return 'scatter'
        if 'bar' in l: return 'bar'
        if 'box' in l: return 'box'
        return 'other'
    
    df['category'] = df['clean_label'].apply(map_label)

    df = df[df['category'] != 'other']


    test_samples = []
    train_samples = []
    

    target_test_per_class = 25  
    target_train_per_class = 15 
    
    categories = ['line', 'scatter', 'bar', 'box']
    
    print("正在进行强制平衡采样...")
    for cat in categories:

        cat_df = df[df['category'] == cat]
        

        total_needed = target_test_per_class + target_train_per_class
        if len(cat_df) < total_needed:
            print(f"⚠️ 警告: 类别 {cat} 数量不足 (只有 {len(cat_df)} 条)，将重复采样或取满。")
            sampled = cat_df.sample(n=len(cat_df), random_state=seed)
        else:
            sampled = cat_df.sample(n=total_needed, random_state=seed)
        

        cat_test = sampled.iloc[:target_test_per_class]

        cat_train = sampled.iloc[target_test_per_class:total_needed]
        
        test_samples.append(cat_test)
        train_samples.append(cat_train)

    test_df = pd.concat(test_samples).sample(frac=1, random_state=seed)
    train_df = pd.concat(train_samples).sample(frac=1, random_state=seed) 

    train_list = train_df.to_dict('records')
    test_list = test_df.to_dict('records')

    print(f"[data_prepare_split] 采样完成。")
    print(f" - 测试集(Test): {len(test_list)} 条 | 分布: {test_df['category'].value_counts().to_dict()}")
    print(f" - 检索集(Demo): {len(train_list)} 条 | 分布: {train_df['category'].value_counts().to_dict()}")

    return train_list, test_list, selected_keys