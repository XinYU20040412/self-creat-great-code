#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清洗课堂问卷样例并进行系统聚类
要求：
  - 姓名列保留为标签，其余字段按用户要求编码：
    * 前两题使用 one-hot 编码（基于选项 A/B/C/D/E 的首字母）
    * 后两题按出现顺序线性递增赋值（1,2,...）
  - 使用标准化后的特征做层次聚类（Ward/欧氏距离），并保存结果
输出文件：
  - cleaned_features.csv
  - distance_matrix.csv
  - clusters.csv

用法：
  python3 clean_and_cluster.py 原始数据.csv
"""

import sys
import re
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.preprocessing import StandardScaler

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def try_read_csv(path):
    # 尝试常见编码读取
    for enc in ("utf-8", "gbk", "gb2312", "latin1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"成功以编码 {enc} 读取文件")
            return df
        except Exception:
            continue
    raise UnicodeDecodeError("无法以常见编码读取 CSV，请确认文件编码")


def extract_option_letter(s: str):
    # 提取首个 A-E 字母作为选项（忽略大小写），若无则返回原串（去空）
    if pd.isna(s):
        return ''
    s = str(s)
    m = re.search(r'([A-Ea-e])', s)
    if m:
        return m.group(1).upper()
    # 兼容形如 'A.A.' 或 'A.A. 说明' 的情况
    m2 = re.match(r'([A-Ea-e])\b', s)
    if m2:
        return m2.group(1).upper()
    return s.strip()


def ordinal_by_appearance(series: pd.Series):
    # 根据出现顺序给唯一值线性赋值 1..k
    vals = series.fillna('').astype(str)
    uniques = []
    mapping = {}
    for v in vals:
        if v not in mapping:
            mapping[v] = len(mapping) + 1
    return vals.map(mapping).astype(float), mapping


def clean_and_encode(df: pd.DataFrame):
    # 假设第一列是姓名，其余至少4列：前两题 one-hot，后两题 线性赋值
    cols = df.columns.tolist()
    if len(cols) < 5:
        raise ValueError('数据列数不足，期望至少包含姓名+4道题')

    name_col = cols[0]
    q1_col = cols[1]
    q2_col = cols[2]
    q3_col = cols[3]
    q4_col = cols[4]

    print('识别列：')
    print('姓名列:', name_col)
    print('题1（one-hot）:', q1_col)
    print('题2（one-hot）:', q2_col)
    print('题3（线性赋值）:', q3_col)
    print('题4（线性赋值）:', q4_col)

    res = pd.DataFrame()
    res[name_col] = df[name_col].astype(str)

    # 处理前两题：提取选项字母并做 one-hot
    q1_letters = df[q1_col].apply(extract_option_letter)
    q2_letters = df[q2_col].apply(extract_option_letter)

    q1_dummies = pd.get_dummies(q1_letters, prefix='Q1')
    q2_dummies = pd.get_dummies(q2_letters, prefix='Q2')

    # 处理后两题：按出现顺序线性赋值
    q3_numeric, q3_map = ordinal_by_appearance(df[q3_col])
    q4_numeric, q4_map = ordinal_by_appearance(df[q4_col])

    res = pd.concat([res, q1_dummies, q2_dummies], axis=1)
    res[q3_col + '_ord'] = q3_numeric
    res[q4_col + '_ord'] = q4_numeric

    return res, (name_col, q1_col, q2_col, q3_col, q4_col), (q3_map, q4_map)


def cluster_and_save(feature_df: pd.DataFrame, name_col: str, out_prefix='cleaned'):
    # feature_df 包含姓名列与数值特征
    names = feature_df[name_col].astype(str)
    X = feature_df.drop(columns=[name_col]).values.astype(float)

    # 标准化
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # 计算距离和层次聚类（使用 Ward 方法，隐含欧氏距离）
    Z = linkage(Xs, method='ward')
    dist_vec = pdist(Xs, metric='euclidean')
    dist_mat = squareform(dist_vec)

    # 保存距离矩阵
    dm = pd.DataFrame(dist_mat, index=names, columns=names)
    dm.to_csv(f'{out_prefix}_distance_matrix.csv', encoding='utf-8-sig')

    # 绘制树状图
    plt.figure(figsize=(10, 6))
    dendrogram(Z, labels=names.tolist(), leaf_rotation=90)
    plt.title('系统聚类树状图 (Ward)')
    plt.tight_layout()
    plt.savefig(f'{out_prefix}_dendrogram.png', dpi=200)
    try:
        plt.show()
    except Exception:
        pass

    # 切为若干类（默认为3类，可按需修改）
    n_clusters = 3
    labels = fcluster(Z, n_clusters, criterion='maxclust')

    cluster_df = pd.DataFrame({name_col: names, 'cluster': labels})
    cluster_df.to_csv(f'{out_prefix}_clusters.csv', index=False, encoding='utf-8-sig')

    # 保存标准化特征
    feat_names = feature_df.drop(columns=[name_col]).columns.tolist()
    df_feats = pd.DataFrame(Xs, index=names, columns=feat_names)
    df_feats.to_csv(f'{out_prefix}_cleaned_features.csv', encoding='utf-8-sig')

    print('\n聚类完成，结果已保存：')
    print(f" - 特征：{out_prefix}_cleaned_features.csv")
    print(f" - 距离矩阵：{out_prefix}_distance_matrix.csv")
    print(f" - 聚类标签：{out_prefix}_clusters.csv")
    print(f" - 树状图：{out_prefix}_dendrogram.png")

    return Z, dm, cluster_df


def main(csv_path):
    if not os.path.exists(csv_path):
        print('未找到文件：', csv_path)
        return
    df = try_read_csv(csv_path)
    print('\n原始数据预览：')
    print(df.head().to_string())

    clean_df, cols_info, maps = clean_and_encode(df)
    name_col = cols_info[0]

    print('\n编码后特征预览：')
    print(clean_df.head().to_string())

    # 保存编码映射说明
    q3_map, q4_map = maps
    with open('encoding_maps.txt', 'w', encoding='utf-8') as f:
        f.write('题目编码映射说明\n')
        f.write('Q3 映射（出现顺序->数值）：\n')
        for k, v in q3_map.items():
            f.write(f'{v} : {k}\n')
        f.write('\nQ4 映射（出现顺序->数值）：\n')
        for k, v in q4_map.items():
            f.write(f'{v} : {k}\n')
    print('\n已保存编码映射说明：encoding_maps.txt')

    cluster_and_save(clean_df, name_col, out_prefix='cleaned')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('用法: python3 clean_and_cluster.py 原始数据.csv')
    else:
        main(sys.argv[1])
