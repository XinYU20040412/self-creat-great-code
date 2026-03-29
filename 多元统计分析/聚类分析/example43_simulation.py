import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import warnings

# 全局设置（与例4.3一致）
np.random.seed(123)
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 为避免在超大样本上耗尽内存，超过该阈值将跳过系统聚类计算
MAX_HC_SAMPLES = 2000


def example43_simulation_clustering(n: int, plot_dendrogram: bool = True):
    """
    严格按照例4.3的模拟方法完成聚类分析（含若干实用防护）。
    返回：系统聚类准确率（或np.nan如果被跳过）、KMeans准确率、结果统计DataFrame
    """
    # 1. 模拟数据生成
    x_class0 = np.random.normal(loc=0, scale=0.3, size=n * 10).reshape((n, 10))
    x_class1 = np.random.normal(loc=1, scale=0.3, size=n * 10).reshape((n, 10))
    X = np.append(x_class0, x_class1, axis=0)
    y_true = np.array([0] * n + [1] * n)
    total_samples = 2 * n

    print('\n' + '=' * 60)
    print(f'样本量 n={n}，总样本量={total_samples} 开始聚类分析')

    # 2. 系统聚类（条件允许时执行）
    acc_hc = np.nan
    hc_performed = False
    if total_samples <= MAX_HC_SAMPLES:
        try:
            D = pdist(X)
            H = sch.linkage(D)
            y_hc = sch.cut_tree(H, n_clusters=2).flatten()
            hc_performed = True
            # 统计
            hc_count = pd.Series(y_hc).value_counts().sort_index()
            acc_hc_1 = (y_hc == y_true).mean()
            acc_hc_2 = ((1 - y_hc) == y_true).mean()
            acc_hc = max(acc_hc_1, acc_hc_2)
            print('\n系统聚类统计：')
            print(hc_count.to_dict())
            print(f'系统聚类准确率：{acc_hc:.4%}')
            if plot_dendrogram:
                plt.figure(figsize=(12, 5))
                sch.dendrogram(H, truncate_mode='lastp', p=20)
                plt.title(f'系统聚类树状图（n={n}）')
                plt.xlabel('样本/节点')
                plt.ylabel('距离')
                plt.show()
        except Exception as e:
            warnings.warn(f'系统聚类计算失败，原因: {e}，将跳过系统聚类。')
            acc_hc = np.nan
    else:
        warnings.warn(f'总样本量 {total_samples} 超过 {MAX_HC_SAMPLES}，已跳过系统聚类以避免内存/时间问题。')

    # 3. KMeans聚类
    km_model = KMeans(n_clusters=2, random_state=123, n_init=10)
    y_km = km_model.fit_predict(X)
    km_count = pd.Series(y_km).value_counts().sort_index()
    acc_km_1 = (y_km == y_true).mean()
    acc_km_2 = ((1 - y_km) == y_true).mean()
    acc_km = max(acc_km_1, acc_km_2)

    print('\nKMeans聚类统计：')
    print(km_count.to_dict())
    print(f'KMeans聚类准确率：{acc_km:.4%}')

    # 绘图（仅二维散点，取前两个维度）
    try:
        plt.figure(figsize=(8, 6))
        plt.scatter(X[:, 0], X[:, 1], c=y_km, cmap='viridis', alpha=0.7)
        plt.title(f'KMeans聚类结果散点图（n={n}）')
        plt.xlabel('维度1')
        plt.ylabel('维度2')
        plt.grid(alpha=0.3)
        plt.show()
    except Exception:
        warnings.warn('绘图失败（可能无显示环境），已跳过散点图。')

    res_df = pd.DataFrame({
        '单类样本量n': [n],
        '总样本量': [total_samples],
        '系统聚类执行': [hc_performed],
        '系统聚类准确率': [acc_hc],
        'KMeans聚类准确率': [acc_km]
    })

    print(f'样本量 n={n} 分析完成')
    return acc_hc, acc_km, res_df


def run_batch(n_list=None):
    if n_list is None:
        n_list = [20, 50, 100, 1000, 10000]

    all_results = []
    for n in n_list:
        plot_dendro = True if n <= 1000 else False
        acc_hc, acc_km, r = example43_simulation_clustering(n, plot_dendrogram=plot_dendro)
        all_results.append(r)

    final_result = pd.concat(all_results, ignore_index=True)
    # 格式化并打印
    df_disp = final_result.copy()
    df_disp['系统聚类准确率'] = df_disp['系统聚类准确率'].apply(lambda x: f"{x:.4%}" if pd.notna(x) else '跳过')
    df_disp['KMeans聚类准确率'] = df_disp['KMeans聚类准确率'].apply(lambda x: f"{x:.4%}")
    print('\n' + '=' * 60)
    print('所有样本量聚类结果汇总：')
    print(df_disp.to_string(index=False))

    # 绘制对比图（数值型）
    try:
        plt.figure(figsize=(10, 6))
        xs = final_result['单类样本量n']
        plt.plot(xs, final_result['系统聚类准确率'], marker='o', label='系统聚类准确率')
        plt.plot(xs, final_result['KMeans聚类准确率'], marker='s', label='KMeans聚类准确率')
        plt.xscale('log')
        plt.xlabel('单类样本量 n（对数刻度）')
        plt.ylabel('聚类准确率')
        plt.title('不同样本量下聚类准确率对比')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()
    except Exception:
        warnings.warn('绘图失败（可能无显示环境），已跳过准确率对比图。')

    # 保存结果到CSV
    final_result.to_csv('example43_simulation_results.csv', index=False)
    print('\n已保存结果到 example43_simulation_results.csv')
    return final_result


if __name__ == '__main__':
    run_batch()
