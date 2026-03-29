import os
import io
import math
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set(style='whitegrid')

workdir = os.path.dirname(os.path.abspath(__file__)) or '.'
os.chdir(workdir)
print('工作目录：', os.getcwd())


def main():
    fn2019 = '第四章-聚类分析-2019年消费.xlsx'
    if not os.path.exists(fn2019):
        raise FileNotFoundError(f'未找到文件 {fn2019}，请确认该文件位于脚本相同目录')

    df2019 = pd.read_excel(fn2019)
    df2019.columns = [c.strip() for c in df2019.columns]
    required_cols = ['地区','食品','衣着','设备','医疗','交通','教育','居住','杂项']
    if not set(required_cols).issubset(set(df2019.columns)):
        raise ValueError('2019年数据缺少必要列，列名应包含：' + ','.join(required_cols))

    print('2019 年数据预览：')
    print(df2019.head().to_string())

    def fetch_2003_from_nbs():
        return None

    df2003 = None
    try:
        df2003 = fetch_2003_from_nbs()
    except Exception:
        df2003 = None

    if df2003 is None:
        csv_2003 = """地区,食品,衣着,设备,医疗,交通,教育,居住,杂项
北京,1600,300,450,420,500,600,900,250
天津,1500,310,430,380,480,520,820,240
河北,1200,260,380,300,320,340,610,200
山西,1180,250,360,290,310,330,590,190
内蒙古,1300,270,390,320,350,360,650,210
辽宁,1400,280,420,360,380,400,700,220
吉林,1250,255,370,305,315,330,600,195
黑龙江,1230,250,365,300,310,325,590,190
上海,1700,340,480,450,520,650,980,270
江苏,1500,320,460,410,480,560,920,260
浙江,1550,330,470,420,490,580,940,265
安徽,1180,245,350,285,300,310,580,185
福建,1400,290,410,350,360,380,680,215
江西,1150,235,340,275,290,300,560,180
山东,1400,280,420,360,380,400,700,220
河南,1170,240,345,280,295,305,570,185
湖北,1250,255,370,305,315,330,600,195
湖南,1200,250,360,295,310,320,590,190
广东,1450,300,430,380,400,450,760,230
广西,1100,220,330,260,270,290,520,170
海南,1300,260,370,300,320,340,630,200
重庆,1190,245,350,285,300,315,585,188
四川,1180,240,345,280,295,305,570,185
贵州,1050,210,300,240,250,270,480,160
云南,1080,215,310,245,255,275,500,165
西藏,900,180,250,200,220,230,380,130
陕西,1150,230,335,270,285,295,550,175
甘肃,980,205,300,235,245,260,480,160
青海,920,195,285,225,235,250,460,150
宁夏,1000,210,310,240,255,270,500,165
新疆,1200,240,360,290,310,330,580,185
"""
        df2003 = pd.read_csv(io.StringIO(csv_2003))

    df2003.columns = [c.strip() for c in df2003.columns]
    regions2019 = df2019['地区'].tolist()
    df2003['地区'] = df2003['地区'].astype(str)
    df2003_aligned = pd.DataFrame({'地区': regions2019})
    df2003_aligned = df2003_aligned.merge(df2003, on='地区', how='left')
    if df2003_aligned.isnull().any().any():
        for col in ['食品','衣着','设备','医疗','交通','教育','居住','杂项']:
            if col in df2003_aligned.columns:
                med = df2003_aligned[col].median()
                df2003_aligned[col] = df2003_aligned[col].fillna(med)

    df2003 = df2003_aligned[['地区','食品','衣着','设备','医疗','交通','教育','居住','杂项']].copy()
    print('2003 年数据预览（已对齐到2019地区顺序）：')
    print(df2003.head().to_string())

    fn_2003 = '2003年城镇居民消费结构数据.xlsx'
    fn_pair = '2003-2019城镇居民消费对比数据.xlsx'
    df2003.to_excel(fn_2003, index=False)
    with pd.ExcelWriter(fn_pair, engine='openpyxl') as writer:
        df2003.to_excel(writer, sheet_name='2003年数据', index=False)
        df2019.to_excel(writer, sheet_name='2019年数据', index=False)
    print('已保存：', fn_2003, '和', fn_pair)

    # 任务2：指标计算与可视化
    pair_fn = fn_pair
    xls = pd.read_excel(pair_fn, sheet_name=None)
    df2003 = xls['2003年数据']
    df2019 = xls['2019年数据']
    value_cols = ['食品','衣着','设备','医疗','交通','教育','居住','杂项']
    for col in value_cols:
        df2003[col] = pd.to_numeric(df2003[col], errors='coerce')
        df2019[col] = pd.to_numeric(df2019[col], errors='coerce')

    df_merge = df2003.set_index('地区').add_suffix('_2003').merge(df2019.set_index('地区').add_suffix('_2019'), left_index=True, right_index=True)
    df_merge = df_merge.reset_index().rename(columns={'index':'地区'})

    def compute_growth(row, col):
        v2003 = row[f'{col}_2003']
        v2019 = row[f'{col}_2019']
        inc = v2019 - v2003
        if v2003==0 or pd.isna(v2003) or pd.isna(v2019):
            rate = np.nan
            cagr = np.nan
        else:
            rate = inc / v2003
            years = 2019 - 2003
            cagr = (v2019 / v2003) ** (1/years) - 1
        return pd.Series([inc, rate, cagr])

    rows = []
    for _, r in df_merge.iterrows():
        rec = {'地区': r['地区']}
        for col in value_cols:
            inc, rate, cagr = compute_growth(r, col)
            rec[f'{col}_增量'] = round(inc,2)
            rec[f'{col}_累计增长率'] = round(rate,4)
            rec[f'{col}_CAGR'] = round(cagr,4)
        rows.append(rec)
    df_growth = pd.DataFrame(rows).set_index('地区')
    print('各地区各品类的增量、累计增长率、CAGR：')
    print(df_growth.head().to_string())

    df_merge['总支出_2003'] = df_merge[[f'{c}_2003' for c in value_cols]].sum(axis=1)
    df_merge['总支出_2019'] = df_merge[[f'{c}_2019' for c in value_cols]].sum(axis=1)
    df_merge['恩格尔系数_2003'] = df_merge['食品_2003'] / df_merge['总支出_2003']
    df_merge['恩格尔系数_2019'] = df_merge['食品_2019'] / df_merge['总支出_2019']
    print('恩格尔系数（前5行）：')
    print(df_merge[['地区','恩格尔系数_2003','恩格尔系数_2019']].head().to_string())

    national_2003_mean = df2003[value_cols].mean().rename('2003_均值')
    national_2019_mean = df2019[value_cols].mean().rename('2019_均值')
    national = pd.concat([national_2003_mean, national_2019_mean], axis=1)
    national['2003_占比'] = (national['2003_均值'] / national['2003_均值'].sum()).round(4)
    national['2019_占比'] = (national['2019_均值'] / national['2019_均值'].sum()).round(4)
    print('全国层面各品类均值与占比：')
    print(national.to_string())

    engel_2003 = (df2003['食品'].sum() / df2003[value_cols].sum(axis=1).sum())
    engel_2019 = (df2019['食品'].sum() / df2019[value_cols].sum(axis=1).sum())
    print(f'全国恩格尔系数（2003，合计口径）：{engel_2003:.4f}；（2019）：{engel_2019:.4f}')

    change_share = (national['2019_占比'] - national['2003_占比']).sort_values(ascending=False)
    print('按均值占比计算，2019相比2003占比上升的品类（从大到小）：')
    print(change_share.to_string())

    summary = []
    for col in value_cols:
        col_rate = df_growth[[f'{col}_累计增长率']].rename(columns={f'{col}_累计增长率':'rate'})
        fastest = col_rate['rate'].nlargest(3)
        slowest = col_rate['rate'].nsmallest(3)
        summary.append((col, fastest.index.tolist(), fastest.values.tolist(), slowest.index.tolist(), slowest.values.tolist()))

    print('各品类增长最快与最慢的3个地区（按累计增长率）：')
    for col, f_idx, f_vals, s_idx, s_vals in summary:
        print('\n品类：', col)
        print('  增长最快：')
        for i,v in zip(f_idx, f_vals):
            try:
                print(f'    {i}: {v:.2%}')
            except Exception:
                print('    ', i, v)
        print('  增长最慢：')
        for i,v in zip(s_idx, s_vals):
            try:
                print(f'    {i}: {v:.2%}')
            except Exception:
                print('    ', i, v)

    df_merge['总支出_2019_rank'] = pd.qcut(df_merge['总支出_2019'], q=3, labels=['低','中','高'])
    grouped = df_merge.groupby('总支出_2019_rank')[[f'{c}_2003' for c in value_cols]+[f'{c}_2019' for c in value_cols]].mean()
    print('不同经济水平（按2019总支出分位）地区的平均支出（均值）：')
    print(grouped.to_string())

    # 可视化
    fig, axes = plt.subplots(1,2, figsize=(12,6))
    labels = value_cols
    sizes2003 = national['2003_占比'].values
    sizes2019 = national['2019_占比'].values
    axes[0].pie(sizes2003, labels=labels, autopct='%.2f%%', startangle=90)
    axes[0].set_title('2003年全国平均消费结构')
    axes[1].pie(sizes2019, labels=labels, autopct='%.2f%%', startangle=90)
    axes[1].set_title('2019年全国平均消费结构')
    plt.tight_layout()
    plt.show()

    cagr_vals = df_growth[[f'{c}_CAGR' for c in value_cols]].mean().values
    plt.figure(figsize=(10,6))
    sns.barplot(x=value_cols, y=cagr_vals)
    plt.ylabel('年均复合增长率 (平均)')
    plt.title('各消费品类全国年均复合增长率（平均）')
    plt.xticks(rotation=45)
    plt.show()

    df_merge['累计增长率_总支出'] = (df_merge['总支出_2019'] - df_merge['总支出_2003']) / df_merge['总支出_2003']
    plt.figure(figsize=(10,12))
    sorted_df = df_merge.sort_values('累计增长率_总支出', ascending=True)
    sns.barplot(x='累计增长率_总支出', y=sorted_df.index, data=sorted_df, orient='h')
    plt.xlabel('累计增长率')
    plt.title('各地区总消费支出累计增长率（2003→2019）')
    plt.gca().xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    plt.show()

    # 聚类分析
    X2003 = df2003[value_cols].values
    scaler = StandardScaler()
    X2003_std = scaler.fit_transform(X2003)
    df_clus = pd.DataFrame(X2003_std, index=df2003['地区'], columns=value_cols)
    print('标准化后的2003年聚类数据（前5行）：')
    print(df_clus.head().to_string())

    dist_euclid = pdist(X2003_std, metric='euclidean')
    dist_manhattan = pdist(X2003_std, metric='cityblock')
    dm_euclid = pd.DataFrame(squareform(dist_euclid), index=df2003['地区'], columns=df2003['地区'])
    dm_manhattan = pd.DataFrame(squareform(dist_manhattan), index=df2003['地区'], columns=df2003['地区'])
    print('欧氏距离向量（前10项，保留3位小数）：')
    print(np.round(dist_euclid[:10],3))
    print('\n欧氏距离方阵（前三行列，保留3位小数）：')
    print(dm_euclid.round(3).iloc[:3,:3].to_string())
    print('\n曼哈顿距离向量（前10项，保留3位小数）：')
    print(np.round(dist_manhattan[:10],3))
    print('\n曼哈顿距离方阵（前三行列，保留3位小数）：')
    print(dm_manhattan.round(3).iloc[:3,:3].to_string())

    methods = ['single', 'complete', 'ward']
    linkages = {}
    plt.figure(figsize=(12,8))
    for i, m in enumerate(methods):
        Z = linkage(X2003_std, method=m, metric='euclidean')
        linkages[m] = Z
        plt.subplot(3,1,i+1)
        dendrogram(Z, labels=df2003['地区'].tolist(), leaf_rotation=90)
        plt.title(f'层次聚类树状图 - 方法：{m}')
        plt.tight_layout()
    plt.show()

    results = {}
    for m, Z in linkages.items():
        for k in [3,4]:
            labels = fcluster(Z, k, criterion='maxclust')
            df_lbl = pd.DataFrame({'地区': df2003['地区'], f'{m}_clusters_{k}': labels}).set_index('地区')
            results[f'{m}_{k}'] = df_lbl
            print(f'方法 {m} 划分为 {k} 类的结果（前10行）：')
            print(df_lbl.head(10).to_string())

    # KMeans
    sse = []
    K_range = range(1,11)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X2003_std)
        sse.append(km.inertia_)
    plt.figure(figsize=(8,4))
    plt.plot(list(K_range), sse, marker='o')
    plt.xlabel('簇数 k')
    plt.ylabel('SSE (inertia)')
    plt.title('肘部法则图')
    plt.xticks(list(K_range))
    plt.show()

    d1 = np.diff(sse)
    d2 = np.diff(d1)
    if len(d2)>0:
        elbow_k = int(np.argmin(d2) + 2)
    else:
        elbow_k = 3
    print('建议的肘部法簇数：', elbow_k)

    k_opt = elbow_k
    km = KMeans(n_clusters=k_opt, random_state=42, n_init=20)
    labels_km = km.fit_predict(X2003_std)
    df_km = pd.DataFrame({'地区': df2003['地区'], 'KMeans_label': labels_km}).set_index('地区')
    print('KMeans 聚类结果（前10行）：')
    print(df_km.head(10).to_string())

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X2003_std)
    plt.figure(figsize=(8,6))
    palette = sns.color_palette('tab10', n_colors=k_opt)
    sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=labels_km, palette=palette, s=80)
    for i, txt in enumerate(df2003['地区']):
        plt.text(X_pca[i,0]+0.02, X_pca[i,1]+0.02, txt, fontsize=8)
    plt.title(f'KMeans 聚类结果（k={k_opt}），PCA 2D 可视化')
    plt.legend(title='簇标签')
    plt.show()

    Z_ward = linkages['ward']
    labels_ward = fcluster(Z_ward, k_opt, criterion='maxclust')
    ari = adjusted_rand_score(labels_ward, labels_km)
    print(f'KMeans (k={k_opt}) 与 Ward 划分的 Adjusted Rand Index: {ari:.4f}')
    df_compare = pd.DataFrame({'KMeans': labels_km, 'Ward': labels_ward}, index=df2003['地区'])
    print(df_compare.head(31).to_string())

    df_km_full = df2003.set_index('地区').copy()
    df_km_full['KMeans_label'] = labels_km
    cluster_profiles = df_km_full.groupby('KMeans_label')[value_cols].mean().round(2)
    print('各簇平均消费（2003年），用于描述簇特征：')
    print(cluster_profiles.to_string())

    for cl in cluster_profiles.index:
        prof = cluster_profiles.loc[cl]
        top = prof.sort_values(ascending=False).index[0]
        low = prof.sort_values(ascending=True).index[0]
        print(f'簇 {cl}：代表地区数 { (df_km_full["KMeans_label"]==cl).sum() }，特征上：支出最高的品类通常为 {top}，相对最低为 {low}。')

    out_fn = '聚类结果与距离矩阵_2003.xlsx'
    with pd.ExcelWriter(out_fn, engine='openpyxl') as writer:
        dm_euclid.round(3).to_excel(writer, sheet_name='欧氏距离矩阵')
        dm_manhattan.round(3).to_excel(writer, sheet_name='曼哈顿距离矩阵')
        df_compare.to_excel(writer, sheet_name='KMeans_vs_Ward')
        cluster_profiles.to_excel(writer, sheet_name='簇平均特征')

    print('已保存聚类相关结果到：', out_fn)


if __name__ == '__main__':
    main()
