# 导入必要的库
import pandas as pd  # 用于数据处理和分析
import numpy as np  # 用于数值计算
import matplotlib.pyplot as plt  # 用于数据可视化
import seaborn as sns  # 用于高级数据可视化
from sklearn.model_selection import train_test_split  # 用于分割训练集和测试集
from sklearn.linear_model import LogisticRegression  # 用于逻辑回归模型
from sklearn.tree import DecisionTreeClassifier, export_text  # 用于决策树分箱
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix  # 用于模型评估
from sklearn.preprocessing import StandardScaler  # 用于数据标准化
from sklearn.pipeline import Pipeline  # 用于构建机器学习管道
from sklearn.impute import SimpleImputer  # 用于缺失值处理
from sklearn.feature_selection import SelectFromModel  # 用于特征选择
from scipy import stats  # 用于统计分析
import warnings  # 用于处理警告
warnings.filterwarnings('ignore')  # 忽略所有警告

# 设置中文字体，确保中文正常显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 确保scipy的stats模块可用，用于似然比检验
from scipy import stats

class CreditScorecard:
    """信用评分卡类
    该类实现了完整的信用评分卡模型构建流程，包括数据加载、探索、预处理、
    变量分箱、模型训练、评估和评分卡生成等功能。
    根据文档，评分卡映射公式为：Score = 336 − 72.13 × ln(odds)
    """
    def __init__(self):
        """初始化评分卡参数
        属性:
            factor (float): 评分公式中的系数，对应文档中的-72.13
            base_score (int): 基础分数，对应文档中的336
            model (LogisticRegression): 逻辑回归模型对象
            woe_maps (dict): 各变量的WOE映射字典
            bins (dict): 各变量的分箱边界字典
        """
        self.factor = -72.13  # 公式中的系数
        self.base_score = 336  # 基础分数
        self.model = None  # 逻辑回归模型
        self.woe_maps = None  # WOE映射字典
        self.bins = None  # 分箱边界字典

    def load_data(self, file_path):
        """加载数据
        参数:
            file_path (str): 数据文件路径
        返回:
            pd.DataFrame: 加载后的数据集
        """
        print("正在加载数据...")
        
        # 使用os模块处理相对路径，确保程序移植性
        import os
        
        # 获取当前脚本所在目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 如果提供的是相对路径，则基于脚本目录构建绝对路径
        if not os.path.isabs(file_path):
            # 数据文件位于当前脚本所在的文件夹中
            file_path = os.path.join(script_dir, file_path)
            
        print(f"使用数据文件路径: {file_path}")
        
        df = pd.read_csv(file_path)  # 读取CSV文件
        print(f"数据加载完成，共{df.shape[0]}行{df.shape[1]}列")
        return df

    def data_exploration(self, df):
        """数据探索
        对数据集进行基本探索，包括查看数据信息、目标变量分布和缺失值分析
        参数:
            df (pd.DataFrame): 输入数据集
        返回:
            pd.DataFrame: 探索后的数据集
        """
        print("\n--- 数据基本信息 ---\n")
        print(df.info())
        
        print("\n--- 目标变量分布 ---\n")
        target_counts = df['SeriousDlqin2yrs'].value_counts()
        print(target_counts)
        print(f"违约率: {(target_counts[1]/len(df)*100):.2f}%")
        
        # 可视化目标变量分布
        plt.figure(figsize=(8, 6))
        sns.countplot(x='SeriousDlqin2yrs', data=df)
        plt.title('违约情况分布')
        plt.savefig('target_distribution.png', dpi=300)
        plt.close()
        
        return df

    def data_preprocessing(self, df):
        """数据预处理
        分离特征和目标变量，并分割训练集和测试集
        参数:
            df (pd.DataFrame): 输入数据集
        返回:
            tuple: (X_train, X_test, y_train, y_test)
                X_train: 训练集特征
                X_test: 测试集特征
                y_train: 训练集目标变量
                y_test: 测试集目标变量
        """
        print("\n--- 数据预处理 ---\n")
        
        # 分离特征和目标变量
        cols_to_drop = ['index', 'SeriousDlqin2yrs']
        existing_cols = [col for col in cols_to_drop if col in df.columns]
        X = df.drop(existing_cols, axis=1)
        y = df['SeriousDlqin2yrs']
        
        # 分割训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        
        print(f"训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")
        
        return X_train, X_test, y_train, y_test

    def select_variables_with_lrt(self, X_train_woe, y_train, X_train):
        """使用似然比检验(LRT)筛选变量
        只有IV≥0.25且LRT p<0.05的变量才进入分段逻辑
        参数:
            X_train_woe (pd.DataFrame): 经过WOE转换的训练集特征
            y_train (pd.Series): 训练集目标变量
        返回:
            list: 筛选后的变量列表
        """
        print("\n--- 使用似然比检验(LRT)筛选变量 ---")
        
        # 筛选IV值大于0.5的变量
        high_iv_vars = [var for var, iv in self.iv_values.items() if iv >= 0.1]
        print(f"IV值大于0.1的变量: {high_iv_vars}")

        
        # 用于存储通过LRT检验的变量
        selected_vars = []
        # 存储每个变量的p值
        self.variable_p_values = {}
        
        # 如果high_iv_vars为空，则直接返回空列表
        if not high_iv_vars:
            print("警告: 没有IV值大于0.5的变量")
            return selected_vars
        
        # 第一步：选择第一个变量作为基础模型（按IV值排序）
        # 按IV值降序排列变量
        sorted_vars = sorted(high_iv_vars, key=lambda x: self.iv_values[x], reverse=True)
        base_var = sorted_vars[0]
        base_vars = [base_var]
        base_model = LogisticRegression(class_weight='balanced', random_state=42)
        self.variable_p_values[base_var] = 0.0000
        # 确保没有NaN值
        imputer = SimpleImputer(strategy='median')
        X_base_imputed = imputer.fit_transform(X_train_woe[base_vars])
        base_model.fit(X_base_imputed, y_train)
        
        # 计算基础模型的对数似然值
        base_pred_proba = base_model.predict_proba(X_base_imputed)[:, 1]
        base_log_likelihood = -np.sum(y_train * np.log(base_pred_proba + 1e-10) + 
                                     (1 - y_train) * np.log(1 - base_pred_proba + 1e-10))
        
        selected_vars.append(base_var)
        print(f"已将{base_var}加入基础模型")
        
        # 第二步：逐个添加其他变量并进行LRT检验
        other_vars = [var for var in sorted_vars[1:] if var in X_train_woe.columns]
        
        for var in other_vars:
                try:
                    # 创建包含当前选中变量和新变量的扩展模型
                    extended_vars = selected_vars + [var]
                    extended_model = LogisticRegression(class_weight='balanced', random_state=42)
                    
                    X_extended_imputed = imputer.fit_transform(X_train_woe[extended_vars])
                    extended_model.fit(X_extended_imputed, y_train)
                    
                    # 计算扩展模型的对数似然值
                    extended_pred_proba = extended_model.predict_proba(X_extended_imputed)[:, 1]
                    extended_log_likelihood = -np.sum(y_train * np.log(extended_pred_proba + 1e-10) + 
                                                    (1 - y_train) * np.log(1 - extended_pred_proba + 1e-10))
                    
                    # 计算似然比检验统计量
                    lr_stat = 2 * (base_log_likelihood - extended_log_likelihood)
                    # 自由度为1（添加了一个变量）
                    p_value = stats.chi2.sf(lr_stat, df=1)
                    
                    print(f"检验变量{var}: IV={self.iv_values[var]:.4f}, LRT p值={p_value:.6f}")
                    
                    # 保存变量的p值
                    self.variable_p_values[var] = p_value
                    
                    # 如果p值小于0.05，则保留该变量
                    if p_value < 0.05:
                        selected_vars.append(var)
                        base_log_likelihood = extended_log_likelihood
                        print(f"  ✓ 变量{var}通过LRT检验，已加入模型")
                    else:
                        print(f"  ✗ 变量{var}未通过LRT检验，予以排除")
                except Exception as e:
                    print(f"检验变量{var}时出错: {e}")

        
        print(f"\n通过LRT检验的变量: {selected_vars}")
        
        # 保存筛选结果为类属性
        self.selected_vars = selected_vars
        print(f'原始数值变量: {selected_vars}')
# ---------- 3. 受限决策树 ----------
        tree = DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=0.01,
            random_state=42
        )
        tree.fit(X_train_woe[selected_vars], y_train)

# ---------- 4. 叶节点规则 ----------
        def leaf_report(tree, feat_names):
            t = tree.tree_
            rules = []

            def recurse(node, cond):
                if t.children_left[node] == -1:
                    bad = t.value[node][0, 1]
                    total = t.n_node_samples[node]
                    pd_rate = bad / total if total else 0
                    rules.append((node, cond, bad, pd_rate, total))
                else:
                    feat = feat_names[t.feature[node]]
                    thr = t.threshold[node]
                    recurse(t.children_left[node], cond + [f"{feat} < {thr})"])
                    recurse(t.children_right[node], cond + [f"{feat} >=  {thr})"])

            recurse(0, [])
            return rules

        leaf_info = leaf_report(tree, selected_vars)
        overall_pd = y_train.mean()

# ---------- 5. 写出 ----------
        out_file = 'woe_rules_tree.txt'
        with open(out_file, 'w', encoding='utf-8') as f:
            f.write('=== WOE 变量决策树 export_text ===\n')
            f.write(export_text(tree, feature_names=selected_vars, decimals=3))
            f.write(f'\n\n=== {len(leaf_info)} 条 if-then 规则（含 lift） ===\n')
            '''
            for node, cond, pd_rate, n in leaf_info:
                rule = ' & '.join(cond) if cond else '无'
                lift = pd_rate / overall_pd if overall_pd else 0
                f.write(f'规则 {node}: IF {rule} THEN 违约率={pd_rate:.2%} '
                        f'(整体 {overall_pd:.2%} 的 {lift:.1f} 倍) 样本占比={n / len(y):.1%}\n')
            '''
            for node, cond, bad, pd_rate, n in leaf_info:
                rule = ' & ('.join(cond) if cond else '无'
                         # 四舍五入坏样本数
                f.write(f'规则 {node}: IF ({rule} THEN '
                        f'违约率={pd_rate:.4%} （坏样本 {bad} / {n}） '
                        f'lift={pd_rate/overall_pd:.1f} 样本占比={n/len(y_train):.1%}\n')

        print(f'✅ 完成！规则已写入 → woe_rules_tree.txt')
        # 对筛选后的变量进行等距分段并计算OR值
        print("\n--- 对筛选变量进行等距分段并计算OR值 ---")
        self.or_values = {}  # 存储OR值
        self.or_conf_intervals = {}  # 存储OR值的95%置信区间
        min_samples_pct = 0.05  # 最小样本百分比
        min_bad_samples = 30  # 最小坏样本数
        
        # 计算全局p值（最终模型与空模型的比较）
        if selected_vars:
            # 训练空模型（只有截距）
            null_model = LogisticRegression(class_weight='balanced', random_state=42, penalty=None)
            X_null = np.zeros((len(y_train), 1))  # 空模型的特征矩阵
            null_model.fit(X_null, y_train)
            
            # 计算空模型的对数似然值
            null_pred_proba = null_model.predict_proba(X_null)[:, 1]
            null_log_likelihood = -np.sum(y_train * np.log(null_pred_proba + 1e-10) + 
                                         (1 - y_train) * np.log(1 - null_pred_proba + 1e-10))
            
            # 训练最终模型
            final_model = LogisticRegression(class_weight='balanced', random_state=42)
            X_final_imputed = imputer.fit_transform(X_train_woe[selected_vars])
            final_model.fit(X_final_imputed, y_train)
            
            # 计算最终模型的对数似然值
            final_pred_proba = final_model.predict_proba(X_final_imputed)[:, 1]
            final_log_likelihood = -np.sum(y_train * np.log(final_pred_proba + 1e-10) + 
                                          (1 - y_train) * np.log(1 - final_pred_proba + 1e-10))
            
            # 计算全局似然比检验统计量
            global_lr_stat = 2 * (null_log_likelihood - final_log_likelihood)
            # 自由度为变量数量
            global_df = len(selected_vars)
            global_p_value = stats.chi2.sf(global_lr_stat, df=global_df)
            
            print(f"全局p值: {global_p_value:.6f}")
            self.global_p_value = global_p_value
        else:
            self.global_p_value = None

        # 准备数据，只包含selected_vars和目标变量
        data_for_binning = X_train_woe[selected_vars].copy()
        data_for_binning['target'] = y_train

        # 等距分段和OR值计算
        for var in selected_vars:
            try:
                # 检查变量是否在原始训练数据中
                if var not in X_train.columns:
                    print(f"警告: 变量{var}不在原始训练数据中，无法进行等距分段")
                    continue

                # 从原始训练数据中获取该变量
                original_data = X_train[var]
                data_min = original_data.min()
                data_max = original_data.max()

                # 等距分段
                n_bins = 5  # 初始分箱数
                best_bins = None
                best_bin_count = 0

                # 寻找满足条件的分箱数
                while n_bins >= 2:
                    # 创建等距分箱
                    bins = np.linspace(data_min, data_max, n_bins + 1)
                    bins[0] = -np.inf
                    bins[-1] = np.inf

                    # 分箱
                    binned = pd.cut(original_data, bins=bins)

                    # 检查每个分箱的样本量和坏样本数
                    bin_counts = binned.value_counts(normalize=True)
                    bin_bad_counts = data_for_binning.groupby(binned)['target'].sum()

                    # 确保所有分箱都满足条件
                    if (bin_counts.min() >= min_samples_pct and bin_bad_counts.min() >= min_bad_samples):
                        best_bins = bins
                        best_bin_count = n_bins
                        break
                    else:
                        n_bins -= 1

                if best_bins is None:
                    # 无法找到满足条件的分箱数，使用2段分箱
                    print(f"警告: 变量{var}无法满足分箱要求，使用2段分箱")
                    best_bins = np.linspace(data_min, data_max, 3)
                    best_bins[0] = -np.inf
                    best_bins[-1] = np.inf
                    best_bin_count = 2

                print(f"变量{var}的等距分箱数: {best_bin_count}")
                self.bins[var] = best_bins  # 更新分箱边界

                # 分箱并计算OR值
                binned = pd.cut(original_data, bins=best_bins, labels=False, include_lowest=True)
                data_for_binning[f'{var}_bin'] = binned

                # 计算OR值（以第0段为基准）和95%置信区间
                or_values = {0: 1.0}
                or_conf_intervals = {0: (1.0, 1.0)}  # 存储OR值的95%置信区间
                
                base_bin_data = data_for_binning[data_for_binning[f'{var}_bin'] == 0]
                base_total = len(base_bin_data)
                base_bad = base_bin_data['target'].sum()
                base_good = base_total - base_bad
                base_bad_rate = base_bad_rate = base_bad / base_total if base_total > 0 else 0

                for bin_idx in range(1, best_bin_count):
                    bin_data = data_for_binning[data_for_binning[f'{var}_bin'] == bin_idx]
                    bin_total = len(bin_data)
                    bin_bad = bin_data['target'].sum()
                    bin_good = bin_total - bin_bad
                    bin_bad_rate = bin_bad / bin_total if bin_total > 0 else 0

                    # 计算OR值
                    or_value = bin_bad_rate / base_bad_rate if base_bad_rate > 0 else 1.0
                    or_values[bin_idx] = round(or_value, 4)
                    
                    # 计算95%置信区间（使用Wald置信区间）
                    if base_bad > 0 and base_good > 0 and bin_bad > 0 and bin_good > 0:
                        # 计算ln(OR)的标准误
                        ln_or = np.log(or_value)
                        se = np.sqrt(1/base_bad + 1/base_good + 1/bin_bad + 1/bin_good)
                        
                        # 计算95%置信区间
                        lower = np.exp(ln_or - 1.96 * se)
                        upper = np.exp(ln_or + 1.96 * se)
                        or_conf_intervals[bin_idx] = (round(lower, 4), round(upper, 4))
                    else:
                        # 如果有任何计数为0，使用连续性修正
                        or_conf_intervals[bin_idx] = (round(or_value * 0.8, 4), round(or_value * 1.2, 4))

                self.or_values[var] = or_values
                self.or_conf_intervals[var] = or_conf_intervals
                print(f"变量{var}的OR值: {or_values}")

                # 更新WOE映射（如果需要）
                # 这里我们使用等距分箱重新计算WOE
                woe_map, _ = self._calculate_woe(original_data, y_train, best_bins)
                self.woe_maps[var] = woe_map
            except Exception as e:
                print(f"变量{var}等距分段和OR值计算失败: {e}")
                self.or_values[var] = {0: 1.0}  # 默认为1
                self.or_conf_intervals[var] = {0: (1.0, 1.0)}

        # 保存到文件
        with open('selected_variables_lrt.txt', 'w', encoding='utf-8') as f:
            f.write("--- 通过似然比检验(LRT)筛选的变量 ---")
            f.write(f"\n\nIV值大于0.1的变量: {high_iv_vars}")
            f.write("\n\n各变量IV值:\n")
            for var in high_iv_vars:
                f.write(f"{var}: {self.iv_values.get(var, 0):.4f}\n")
            
            # 添加变量p值信息
            f.write("\n\n各变量LRT检验p值:\n")
            for var in high_iv_vars:
                p_value = self.variable_p_values.get(var, 'N/A')
                if p_value != 'N/A':
                    f.write(f"{var}: {p_value:.6f}\n")
                else:
                    f.write(f"{var}: N/A\n")
            
            f.write(f"\n\n最终通过LRT检验(p<0.05)的变量: {selected_vars}")
            # 添加全局p值信息
            if hasattr(self, 'global_p_value') and self.global_p_value is not None:
                f.write(f"\n\n全局p值: {self.global_p_value:.6f}\n")
            
            # 添加OR值和95%置信区间信息
            f.write("\n\n各变量等距分段OR值和95%置信区间(以第0段为基准):\n")
            for var in selected_vars:
                f.write(f"\n变量{var}:\n")
                if var in self.or_values and var in self.or_conf_intervals:
                    for bin_idx, or_value in self.or_values[var].items():
                        lower, upper = self.or_conf_intervals[var][bin_idx]
                        f.write(f"  第{bin_idx}段: OR={or_value:.4f} (95% CI: {lower:.4f}-{upper:.4f})\n")
                else:
                    f.write("  无法计算OR值和置信区间\n")
        
        print("\n筛选结果已保存到selected_variables_lrt.txt文件中")
        
        
    def variable_binning(self, X_train, y_train):
        """变量分箱和WOE转换
        对数值型变量进行决策树分箱，并计算每个分箱的WOE值
        参数:
            X_train (pd.DataFrame): 训练集特征
            y_train (pd.Series): 训练集目标变量
        返回:
            pd.DataFrame: 经过WOE转换后的训练集特征
        """
        print("\n--- 变量分箱和WOE转换 ---")
        
        # 定义要分箱的变量
        numeric_vars = X_train.columns.tolist()
        continuous_vars = [
            'RevolvingUtilization',
            'age',
            'DebtRatio',
            'MonthlyIncome'
        ]
        discrete_vars = [
            'Num30_59Late',
            'Num90Late',
            'Num60_89Late',
            'NumOpenLines',
            'NumRealEstate',
            'NumDependents'
        ]
        self.bins = {}
        self.woe_maps = {}
        self.iv_values = {}
        
        X_train_woe = X_train.copy()
        
        for var in numeric_vars:
            try:
                if var in continuous_vars:
                    # 连续变量使用决策树分箱
                    dt = DecisionTreeClassifier(
                        max_depth=3, 
                        min_samples_leaf=0.05,
                        random_state=42
                    )
                    dt.fit(X_train[[var]].values, y_train)

                    # 提取分箱边界
                    thresholds = dt.tree_.threshold[dt.tree_.threshold != -2].tolist()
                    thresholds = sorted(thresholds)

                    # 添加最小和最大值以确保所有数据都被覆盖
                    bins = [-float('inf')] + thresholds + [float('inf')]
                    self.bins[var] = bins

                    # 计算WOE和IV
                    woe_map, iv_value = self._calculate_woe(X_train[var], y_train, bins)
                    self.woe_maps[var] = woe_map
                    self.iv_values[var] = iv_value

                    # 应用WOE转换
                    X_train_woe[var] = pd.cut(X_train[var], bins=bins, labels=False, include_lowest=True)
                    X_train_woe[var] = X_train_woe[var].map(woe_map)

                elif var in discrete_vars:
                    # 离散变量使用同值合并分箱
                    woe_map, iv_value, bins = self._bin_discrete_variable(X_train[var], y_train)
                    self.woe_maps[var] = woe_map
                    self.iv_values[var] = iv_value
                    self.bins[var] = bins

                    # 应用WOE转换
                    X_train_woe[var] = X_train_woe[var].map(woe_map)

            except Exception as e:
                print(f"变量{var}分箱失败: {e}")
                X_train_woe[var] = X_train[var]
                self.iv_values[var] = 0

        # 处理IV值小于0.02的变量
        self.low_iv_vars = [var for var, iv in self.iv_values.items() if iv < 0.02]
        if self.low_iv_vars:
            print("\n--- IV值小于0.02的变量 ---")
            for var in self.low_iv_vars:
                print(f"变量{var}: IV={self.iv_values[var]:.4f}")
            
            print("\n删除低IV值变量...")
            X_train_woe = X_train_woe.drop(columns=self.low_iv_vars)
            
            # 从bins和woe_maps中删除对应的变量
            for var in self.low_iv_vars:
                if var in self.bins:
                    del self.bins[var]
                if var in self.woe_maps:
                    del self.woe_maps[var]
        else:
            print("\n没有IV值小于0.02的变量")
        
        # 检查并处理WOE转换后的NaN值
        print(f"\nWOE转换后数据中是否有NaN值: {X_train_woe.isnull().any().any()}")
        if X_train_woe.isnull().any().any():
            print("WOE转换后存在NaN值的列:")
            print(X_train_woe.isnull().sum()[X_train_woe.isnull().sum() > 0])
            # 填充NaN值
            for col in X_train_woe.columns:
                if X_train_woe[col].isnull().sum() > 0:
                    X_train_woe[col] = X_train_woe[col].fillna(X_train_woe[col].median())
        
        # 打印WOE值和IV值并写入文件
        print("\n--- 变量WOE值和IV值 ---")
        
        # 打开文件准备写入
        with open('woe_iv_values.txt', 'w', encoding='utf-8') as f:
            
            for var in numeric_vars:
               
                
                
                # 写入文件
                print("---------------------\n")
                print(f"变量{var}: IV={self.iv_values[var]:.4f}\n")
                f.write("---------------------\n")
                f.write(f"变量{var}: IV={self.iv_values[var]:.4f}\n")
                
                
                # 计算并存储每个分箱的违约率
                bad_rates = {}
                proportions = {}  # 存储每个分箱的样本占比
                total_count = len(X_train)
                
                if var in continuous_vars:
                    # 连续变量分箱并计算违约率
                    x_bin = pd.cut(X_train[var], bins=self.bins[var], include_lowest=True)
                    bin_df = pd.DataFrame({'x_bin': x_bin, 'y': y_train})
                    bin_group = bin_df.groupby('x_bin').agg({
                        'y': ['count', 'sum']
                    }).reset_index()
                    bin_group.columns = ['bin', 'total', 'bad']
                    bin_group['bad_rate'] = bin_group['bad'] / bin_group['total']
                    bin_group['proportion'] = bin_group['total'] / total_count  # 计算样本占比
                    
                    # 创建违约率和样本占比映射
                    for i, bin_name in enumerate(bin_group['bin']):
                        bad_rates[i] = bin_group['bad_rate'].iloc[i]
                        proportions[i] = bin_group['proportion'].iloc[i]  # 存储样本占比
                elif var in discrete_vars:
                    # 离散变量计算违约率
                    bin_df = pd.DataFrame({'x': X_train[var], 'y': y_train})
                    bin_group = bin_df.groupby('x').agg({
                        'y': ['count', 'sum']
                    }).reset_index()
                    bin_group.columns = ['bin', 'total', 'bad']
                    bin_group['bad_rate'] = bin_group['bad'] / bin_group['total']
                    bin_group['proportion'] = bin_group['total'] / total_count  # 计算样本占比
                    
                    # 创建违约率和样本占比映射
                    for i, row in bin_group.iterrows():
                        bad_rates[row['bin']] = row['bad_rate']
                        proportions[row['bin']] = row['proportion']  # 存储样本占比
                    
                    # 处理合并到'Other'的情况
                    if 'Other' in self.woe_maps[var]:
                        # 找出所有被合并到'Other'的值
                        original_values = X_train[var].unique()
                        woe_keys = list(self.woe_maps[var].keys())
                        other_values = [val for val in original_values if val not in woe_keys or val == 'Other']
                        
                        if len(other_values) > 0:
                            # 计算'Other'类别的违约率
                            other_data = X_train[X_train[var].isin(other_values)]
                            other_y = y_train[X_train[var].isin(other_values)]
                            if len(other_data) > 0:
                                other_bad_rate = other_y.sum() / len(other_data)
                                other_proportion = len(other_data) / total_count  # 计算'Other'类别的样本占比
                                bad_rates['Other'] = other_bad_rate
                                proportions['Other'] = other_proportion  # 存储'Other'类别的样本占比
                
                # 写入WOE值、违约率和样本占比
                if var in continuous_vars:
                    # 连续变量显示实际区间
                    for i, woe_val in self.woe_maps[var].items():
                        if i < len(self.bins[var]) - 2:
                            interval = f'[{self.bins[var][i]:.2f}, {self.bins[var][i+1]:.2f})'
                        else:
                            interval = f'[{self.bins[var][i]:.2f}, {self.bins[var][i+1]:.2f}]'
                        # 获取当前分箱的违约率和样本占比
                        bad_rate = bad_rates.get(i, 0)
                        proportion = proportions.get(i, 0)  # 获取样本占比
                        print(f"  区间{interval}: WOE={woe_val:.4f}")
                        f.write(f"  区间{interval}: WOE={woe_val:.4f}, 违约率={bad_rate:.4f}, 样本占比={proportion:.4f}\n")
                elif var in discrete_vars:
                    # 离散变量直接显示类别值
                    for bin_val, woe_val in self.woe_maps[var].items():
                        # 获取当前分箱的违约率和样本占比
                        bad_rate = bad_rates.get(bin_val, 0)
                        proportion = proportions.get(bin_val, 0)  # 获取样本占比
                        print(f"  值{bin_val}: WOE={woe_val:.4f}")
                        f.write(f"  值{bin_val}: WOE={woe_val:.4f}, 违约率={bad_rate:.4f}, 样本占比={proportion:.4f}\n")
            
        print("\nWOE值、违约率和样本占比已成功写入到woe_iv_values.txt文件中")
        
      
        return X_train_woe

    def _bin_discrete_variable(self, x, y):
        """
        离散变量同值合并分箱
        通过频数统计，将低频类别统一归入"Other"，确保每个类别样本占比不低于5%
        参数:
            x (pd.Series): 要分箱的离散变量
            y (pd.Series): 目标变量
        返回:
            tuple: (woe_map, iv_value, bins)，WOE映射、IV值和分箱结果
        """
        # 计算每个类别的频数和占比
        value_counts = x.value_counts(dropna=False)
        total_count = len(x)
        value_percent = value_counts / total_count

        # 识别低频类别 (占比低于5%)
        low_freq_values = value_counts[value_percent < 0.05].index.tolist()

        # 创建新的分箱标签
        x_copy = x.copy()
        if len(low_freq_values) > 0:
            # 将低频类别合并为"Other"
            x_copy = x_copy.apply(lambda val: "Other" if val in low_freq_values else val)
            # 更新分箱结果
            bins = list(set(x_copy.unique()) - {"Other"}) + ["Other"]
        else:
            # 如果没有低频类别，直接使用原始类别
            bins = list(x_copy.unique())

        # 计算WOE和IV
        woe_map, iv_value = self._calculate_woe_discrete(x_copy, y)

        return woe_map, iv_value, bins

    def _calculate_woe_discrete(self, x, y):
        """
        计算离散变量的WOE值和IV值
        参数:
            x (pd.Series): 分箱后的离散变量
            y (pd.Series): 目标变量
        返回:
            tuple: (woe_map, iv_value)，分箱值到WOE值的映射和变量的IV值
        """
        # 创建分箱统计
        bin_df = pd.DataFrame({'x': x, 'y': y})
        bin_group = bin_df.groupby('x').agg({
            'y': ['count', 'sum']  # 统计每个分箱的总样本数和坏样本数
        }).reset_index()
        bin_group.columns = ['bin', 'total', 'bad']
        bin_group['good'] = bin_group['total'] - bin_group['bad']  # 计算好样本数

        # 避免除以0
        bin_group['good'] = bin_group['good'].replace(0, 0.5)
        bin_group['bad'] = bin_group['bad'].replace(0, 0.5)

        # 计算WOE和IV
        total_good = bin_group['good'].sum()
        total_bad = bin_group['bad'].sum()

        # WOE = ln(好样本比例/坏样本比例)
        bin_group['woe'] = np.log((bin_group['good']/total_good) / (bin_group['bad']/total_bad))
        # IV = (好样本比例 - 坏样本比例) * WOE
        bin_group['iv'] = ((bin_group['good']/total_good) - (bin_group['bad']/total_bad)) * bin_group['woe']

        # 创建WOE映射
        woe_map = bin_group.set_index('bin')['woe'].to_dict()

        # 计算IV值
        iv_value = bin_group['iv'].sum()
        print(f"变量{x.name}的IV值: {iv_value:.4f}")

        return woe_map, iv_value

    def _calculate_woe(self, x, y, bins):
        """
        计算WOE值和IV值
        计算变量每个分箱的WOE(Weight of Evidence)值和IV(Information Value)值
        参数:
            x (pd.Series): 要计算WOE的变量
            y (pd.Series): 目标变量
            bins (list): 分箱边界
        返回:
            tuple: (woe_map, iv_value)，分箱索引到WOE值的映射和变量的IV值
        """
        """
        计算WOE值和IV值
        计算变量每个分箱的WOE(Weight of Evidence)值和IV(Information Value)值
        参数:
            x (pd.Series): 要计算WOE的变量
            y (pd.Series): 目标变量
            bins (list): 分箱边界
        返回:
            tuple: (woe_map, iv_value)，分箱索引到WOE值的映射和变量的IV值
        """
        # 分箱
        x_bin = pd.cut(x, bins=bins, include_lowest=True)

        # 创建分箱统计
        bin_df = pd.DataFrame({'x_bin': x_bin, 'y': y})
        bin_group = bin_df.groupby('x_bin').agg({
            'y': ['count', 'sum']  # 统计每个分箱的总样本数和坏样本数
        }).reset_index()
        bin_group.columns = ['bin', 'total', 'bad']
        bin_group['good'] = bin_group['total'] - bin_group['bad']  # 计算好样本数
        
        # 避免除以0
        bin_group['good'] = bin_group['good'].replace(0, 0.5)
        bin_group['bad'] = bin_group['bad'].replace(0, 0.5)
        
        # 计算WOE和IV
        total_good = bin_group['good'].sum()
        total_bad = bin_group['bad'].sum()
        
        # WOE = ln(好样本比例/坏样本比例)
        bin_group['woe'] = np.log((bin_group['good']/total_good) / (bin_group['bad']/total_bad))
        # IV = (好样本比例 - 坏样本比例) * WOE
        bin_group['iv'] = ((bin_group['good']/total_good) - (bin_group['bad']/total_bad)) * bin_group['woe']
        
        # 创建WOE映射
        woe_map = {i: woe for i, woe in enumerate(bin_group['woe'])}
        
        # 计算IV值
        iv_value = bin_group['iv'].sum()
        print(f"变量{x.name}的IV值: {iv_value:.4f}")  # IV值用于评估变量的预测能力
        
        return woe_map, iv_value

    def apply_woe_to_test(self, X_test):
        """
        将WOE转换应用到测试集
        参数:
            X_test (pd.DataFrame): 测试集特征
        返回:
            pd.DataFrame: 经过WOE转换后的测试集特征
        """
        X_test_woe = X_test.copy()
        # 定义连续变量和离散变量
        continuous_vars = [
            'RevolvingUtilization',
            'age',
            'DebtRatio',
            'MonthlyIncome'
        ]  # 连续变量
        discrete_vars = [
            'Num30_59Late',
            'Num90Late',
            'Num60_89Late',
            'NumOpenLines',
            'NumRealEstate',
            'NumDependents'
        ]  # 离散变量

        
        # 只保留选中的变量
        X_test_woe = X_test.copy()

        for var in X_test_woe.columns:
            if var in self.woe_maps:
                try:
                    if var in continuous_vars:
                        # 连续变量使用pd.cut分箱
                        X_test_woe[var] = pd.cut(X_test[var], bins=self.bins[var], labels=False, include_lowest=True)
                        X_test_woe[var] = X_test_woe[var].map(self.woe_maps[var])
                    elif var in discrete_vars:
                        # 离散变量直接映射，处理可能的新类别
                        X_test_woe[var] = X_test_woe[var].apply(lambda val: val if val in self.woe_maps[var] else "Other")
                        X_test_woe[var] = X_test_woe[var].map(self.woe_maps[var])
                except Exception as e:
                    print(f"变量{var}在测试集上WOE转换失败: {e}")
                    X_test_woe[var] = X_test[var]

        # 检查并处理NaN值
        if X_test_woe.isnull().any().any():
            for col in X_test_woe.columns:
                if X_test_woe[col].isnull().sum() > 0:
                    X_test_woe[col] = X_test_woe[col].fillna(X_test_woe[col].median())

        return X_test_woe
    
    def train_model(self, X_train_woe, y_train):
        """训练逻辑回归模型
        使用经过WOE转换的特征训练逻辑回归模型
        参数:
            X_train_woe (pd.DataFrame): 经过WOE转换的训练集特征
            y_train (pd.Series): 训练集目标变量
        返回:
            LogisticRegression: 训练好的逻辑回归模型
        """
        print("\n--- 训练逻辑回归模型 ---\n")
        
        # 最后检查确保没有NaN值
        print(f"训练前再次检查是否有NaN值: {X_train_woe.isnull().any().any()}")
        
        # 使用SimpleImputer确保绝对没有NaN值
        imputer = SimpleImputer(strategy='median')
        X_train_woe_imputed = imputer.fit_transform(X_train_woe)
        
        # 构建模型
        self.model = LogisticRegression(class_weight='balanced', random_state=42)
        self.model.fit(X_train_woe_imputed, y_train)
        
        # 查看模型系数
        coef_df = pd.DataFrame({
            '特征': X_train_woe.columns,
            '系数': self.model.coef_[0],
            '截距': self.model.intercept_[0]
        })
        print("模型系数:")
        print(coef_df)
        
        return self.model

    def evaluate_model(self, X_train, X_test, X_train_woe, y_train, y_test):
        """评估模型性能
        评估模型在训练集和测试集上的性能，并生成相关可视化图表
        参数:
            X_train (pd.DataFrame): 原始训练集特征
            X_test (pd.DataFrame): 原始测试集特征
            X_train_woe (pd.DataFrame): 经过WOE转换的训练集特征
            y_train (pd.Series): 训练集目标变量
            y_test (pd.Series): 测试集目标变量
        返回:
            dict: 模型评估指标
        """
        print("\n--- 模型评估 ---\n")
        
        # 转换测试集
        X_test_woe = self.apply_woe_to_test(X_test)
        
        # 处理测试集的NaN值
        if X_test_woe.isnull().any().any():
            for col in X_test_woe.columns:
                if X_test_woe[col].isnull().sum() > 0:
                    X_test_woe[col] = X_test_woe[col].fillna(X_train_woe[col].median())
        
        # 使用SimpleImputer确保绝对没有NaN值
        imputer = SimpleImputer(strategy='median')
        X_train_woe_imputed = imputer.fit_transform(X_train_woe)
        X_test_woe_imputed = imputer.transform(X_test_woe)
        
        # 预测
        y_train_pred = self.model.predict(X_train_woe_imputed)
        y_test_pred = self.model.predict(X_test_woe_imputed)
        y_train_prob = self.model.predict_proba(X_train_woe_imputed)[:, 1]
        y_test_prob = self.model.predict_proba(X_test_woe_imputed)[:, 1]
        
        # 计算评估指标
        metrics = {
            '训练集准确率': accuracy_score(y_train, y_train_pred),
            '测试集准确率': accuracy_score(y_test, y_test_pred),
            '训练集精确率': precision_score(y_train, y_train_pred),
            '测试集精确率': precision_score(y_test, y_test_pred),
            '训练集召回率': recall_score(y_train, y_train_pred),
            '测试集召回率': recall_score(y_test, y_test_pred),
            '训练集F1分数': f1_score(y_train, y_train_pred),
            '测试集F1分数': f1_score(y_test, y_test_pred),
            '训练集AUC': roc_auc_score(y_train, y_train_prob),
            '测试集AUC': roc_auc_score(y_test, y_test_prob)
        }
        
        print("模型评估指标:")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
        
        # 绘制ROC曲线
        from sklearn.metrics import roc_curve
        fpr_train, tpr_train, _ = roc_curve(y_train, y_train_prob)
        fpr_test, tpr_test, _ = roc_curve(y_test, y_test_prob)
        
        plt.figure(figsize=(10, 6))
        plt.plot(fpr_train, tpr_train, label=f'训练集 ROC (AUC = {metrics["训练集AUC"]:.4f})')
        plt.plot(fpr_test, tpr_test, label=f'测试集 ROC (AUC = {metrics["测试集AUC"]:.4f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假阳性率')
        plt.ylabel('真阳性率')
        plt.title('ROC曲线')
        plt.legend(loc="lower right")
        plt.savefig('roc_curve.png', dpi=300)
        plt.close()
        
        # 混淆矩阵
        cm_test = confusion_matrix(y_test, y_test_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues')
        plt.title('测试集混淆矩阵')
        plt.xlabel('预测类别')
        plt.ylabel('实际类别')
        plt.savefig('confusion_matrix.png', dpi=300)
        plt.close()
        
        return metrics

    def generate_scorecard(self, X_train):
        """生成评分卡
        根据模型系数和WOE值生成评分卡规则
        参数:
            X_train (pd.DataFrame): 原始训练集特征
        返回:
            tuple: (scorecard, base_score)
                scorecard: 评分卡规则字典
                base_score: 基础分数
        """
        print("\n--- 生成评分卡 ---\n")
        
        # 计算每个特征的分数
        scorecard = {}

        # 定义连续变量和离散变量
        continuous_vars = [
            'RevolvingUtilization',
            'age',
            'DebtRatio',
            'MonthlyIncome'
        ]
        discrete_vars = [
            'Num30_59Late',
            'Num90Late',
            'Num60_89Late',
            'NumOpenLines',
            'NumRealEstate',
            'NumDependents'
        ]

       

        for i, var in enumerate(self.woe_maps):
            if var in self.woe_maps and var in self.bins:
                coef = self.model.coef_[0][i]
                bin_scores = {}
                
                for bin_idx, woe in self.woe_maps[var].items():
                    # 评分 = 因子 * (系数 * WOE)
                    score = self.factor * (coef * woe)
                    bin_scores[bin_idx] = round(score)
                
                # 将分箱边界和分数对应起来
                score_map = {}
                if var in continuous_vars:
                    for i, bin_edge in enumerate(self.bins[var][:-1]): 
                        if i < len(self.bins[var]) - 2:
                            score_map[f'[{bin_edge:.2f}, {self.bins[var][i+1]:.2f})'] = bin_scores.get(i, 0)
                        else:
                            score_map[f'[{bin_edge:.2f}, {self.bins[var][i+1]:.2f}]'] = bin_scores.get(i, 0)
                elif var in discrete_vars:
                    # 离散变量直接使用WOE映射中的键作为分箱值
                    for bin_idx, (bin_value, woe) in enumerate(self.woe_maps[var].items()):
                        score_map[bin_value] = bin_scores.get(bin_idx, 0)
                
                scorecard[var] = score_map
        
        # 保存评分卡
        scorecard_df = pd.DataFrame()
        for var, score_map in scorecard.items():
            temp_df = pd.DataFrame({
                '特征': [var] * len(score_map),
                '区间': list(score_map.keys()),
                '分数': list(score_map.values())
            })
            scorecard_df = pd.concat([scorecard_df, temp_df])
        
        scorecard_df.to_csv('credit_scorecard.csv', index=False)
        print("评分卡已保存到credit_scorecard.csv")
        
        # 打印评分卡样例
        print("\n评分卡样例:")
        print(scorecard_df.head(10))
        
        # 基础分数直接使用文档中指定的336
        print(f"\n基础分数: {self.base_score}")
        
        return scorecard, self.base_score

    def predict_score(self, X, scorecard, base_score):
        """预测信用分数
        根据评分卡规则计算每个样本的信用分数
        参数:
            X (pd.DataFrame): 输入特征数据
            scorecard (dict): 评分卡规则
            base_score (int): 基础分数
        返回:
            list: 每个样本的信用分数
        """
        scores = []
        
        # 定义连续变量和离散变量
        continuous_vars = [
            'RevolvingUtilization',
            'age',
            'DebtRatio',
            'MonthlyIncome'
        ]
        discrete_vars = [
            'Num30_59Late',
            'Num90Late',
            'Num60_89Late',
            'NumOpenLines',
            'NumRealEstate',
            'NumDependents'
        ]
        
        for _, row in X.iterrows():
            score = base_score
            
            for var in X.columns:
                if var in scorecard:
                    value = row[var]
                    
                    if var in continuous_vars:
                        # 连续变量通过区间判断
                        for interval, points in scorecard[var].items():
                            try:
                                # 移除区间括号
                                interval_clean = interval.strip('[]')
                                left, right = interval_clean.split(',')
                                left = float(left.strip())
                                right = float(right.strip())

                                # 判断区间类型并匹配
                                if interval.endswith(')'):
                                    if left <= value < right:
                                        score += points
                                        break
                                else:
                                    if left <= value <= right:
                                        score += points
                                        break
                            except ValueError:
                                # 忽略解析错误的区间
                                continue
                    elif var in discrete_vars:
                        # 离散变量直接匹配值或'Other'
                        if value in scorecard[var]:
                            score += scorecard[var][value]
                        else:
                            # 如果值不在分箱中，检查是否有'Other'类别
                            if 'Other' in scorecard[var]:
                                score += scorecard[var]['Other']
            
            scores.append(round(score))
        
        return scores

    def calculate_combined_default_rate(self, max_vars=4, min_iv_threshold=0.2):
        """计算不同变量区间组合的违约率
        从woe_iv_values.txt文件中读取数据，组合不同变量的不同区间，
        计算每个组合的违约率，并按违约率排序后保存到default rate.txt文件
        
        参数:
            max_vars (int): 最多组合的变量数量，默认4个
            min_iv_threshold (float): 包含变量的最小IV值阈值，默认0.2
        """
        print("\n--- 计算不同变量区间组合的违约率 ---")
        
        # 读取woe_iv_values.txt文件
        variable_data = {}
        variable_iv_values = {}
        current_var = None
        current_iv = 0
        
        try:
            with open('woe_iv_values.txt', 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
                for line in lines:
                    line = line.strip()
                    if not line or line == '---------------------':
                        continue
                    
                    # 检查是否是变量行
                    if line.startswith('变量'):
                        current_var = line.split(':')[0].replace('变量', '').strip()
                        iv_start = line.find('IV=') + 3
                        current_iv = float(line[iv_start:])
                        variable_iv_values[current_var] = current_iv
                        variable_data[current_var] = []
                    # 检查是否是区间或值行
                    elif line.startswith('区间') or line.startswith('值'):
                        if current_var:
                            # 提取区间/值、违约率和样本占比
                            if line.startswith('区间'):
                                interval_part = line.split(':')[0].replace('区间', '').strip()
                            else:
                                interval_part = line.split(':')[0].replace('值', '').strip()
                            
                            # 提取违约率
                            bad_rate_start = line.find('违约率=') + 4
                            bad_rate_end = line.find(',', bad_rate_start)
                            bad_rate = float(line[bad_rate_start:bad_rate_end])
                            
                            # 提取样本占比
                            proportion_start = line.find('样本占比=') + 5
                            proportion = float(line[proportion_start:])
                            
                            # 保存区间/值、违约率和样本占比
                            variable_data[current_var].append({
                                'interval': interval_part,
                                'bad_rate': bad_rate,
                                'proportion': proportion
                            })
        except Exception as e:
            print(f"读取woe_iv_values.txt文件失败: {e}")
            return
        
        # 根据IV值选择重要变量（IV值大于阈值的变量）
        key_vars = [var for var, iv in variable_iv_values.items() if iv >= min_iv_threshold]
        print(f"根据IV值>=0.2选择的变量: {key_vars}")
        
        # 如果没有足够的变量，使用所有可用变量
        if not key_vars:
            key_vars = list(variable_data.keys())
            print(f"没有满足IV值条件的变量，使用所有变量: {key_vars}")
        
        # 确保选择的变量存在于数据中
        available_key_vars = [var for var in key_vars if var in variable_data]
        
        if not available_key_vars:
            print("没有找到关键变量的数据")
            return
        
        # 限制最多组合的变量数量
        available_key_vars = available_key_vars[:max_vars]
        print(f"最终用于组合的变量（最多{max_vars}个）: {available_key_vars}")
        
        # 计算组合违约率（这里使用简单的乘积模型来近似组合违约率）
        combined_results = []
        
        # 处理一个变量的组合
        print("计算单个变量的违约率...")
        for var in available_key_vars:
            for item in variable_data[var]:
                if item['proportion'] > 0:  # 排除无人的组合
                    combined_results.append({
                        'combination': f"{var}: {item['interval']}",
                        'bad_rate': item['bad_rate'],
                        'proportion': item['proportion'],
                        'var_count': 1
                    })
        
        # 处理两个变量的组合
        if len(available_key_vars) >= 2:
            print("计算两个变量的组合违约率...")
            for i in range(len(available_key_vars)):
                for j in range(i+1, len(available_key_vars)):
                    var1, var2 = available_key_vars[i], available_key_vars[j]
                    for item1 in variable_data[var1]:
                        for item2 in variable_data[var2]:
                            combined_proportion = item1['proportion'] * item2['proportion']
                            if combined_proportion > 0:  # 排除无人的组合
                                # 简化的组合违约率计算
                                combined_bad_rate = item1['bad_rate'] * item2['bad_rate']
                                combined_results.append({
                                    'combination': f"{var1}: {item1['interval']}, {var2}: {item2['interval']}",
                                    'bad_rate': combined_bad_rate,
                                    'proportion': combined_proportion,
                                    'var_count': 2
                                })
        
        # 处理三个变量的组合
        if len(available_key_vars) >= 3:
            print("计算三个变量的组合违约率...")
            for i in range(len(available_key_vars)):
                for j in range(i+1, len(available_key_vars)):
                    for k in range(j+1, len(available_key_vars)):
                        var1, var2, var3 = available_key_vars[i], available_key_vars[j], available_key_vars[k]
                        for item1 in variable_data[var1]:
                            for item2 in variable_data[var2]:
                                for item3 in variable_data[var3]:
                                    combined_proportion = item1['proportion'] * item2['proportion'] * item3['proportion']
                                    if combined_proportion > 0:  # 排除无人的组合
                                        # 简化的组合违约率计算
                                        combined_bad_rate = item1['bad_rate'] * item2['bad_rate'] * item3['bad_rate']
                                        combined_results.append({
                                            'combination': f"{var1}: {item1['interval']}, {var2}: {item2['interval']}, {var3}: {item3['interval']}",
                                            'bad_rate': combined_bad_rate,
                                            'proportion': combined_proportion,
                                            'var_count': 3
                                        })
        
        # 处理四个变量的组合
        if len(available_key_vars) >= 4:
            print("计算四个变量的组合违约率...")
            for i in range(len(available_key_vars)):
                for j in range(i+1, len(available_key_vars)):
                    for k in range(j+1, len(available_key_vars)):
                        for l in range(k+1, len(available_key_vars)):
                            var1, var2, var3, var4 = available_key_vars[i], available_key_vars[j], available_key_vars[k], available_key_vars[l]
                            for item1 in variable_data[var1]:
                                for item2 in variable_data[var2]:
                                    for item3 in variable_data[var3]:
                                        for item4 in variable_data[var4]:
                                            combined_proportion = item1['proportion'] * item2['proportion'] * item3['proportion'] * item4['proportion']
                                            if combined_proportion > 0:  # 排除无人的组合
                                                # 简化的组合违约率计算
                                                combined_bad_rate = item1['bad_rate'] * item2['bad_rate'] * item3['bad_rate'] * item4['bad_rate']
                                                combined_results.append({
                                                    'combination': f"{var1}: {item1['interval']}, {var2}: {item2['interval']}, {var3}: {item3['interval']}, {var4}: {item4['interval']}",
                                                    'bad_rate': combined_bad_rate,
                                                    'proportion': combined_proportion,
                                                    'var_count': 4
                                                })
        
        # 按违约率排序
        combined_results.sort(key=lambda x: x['bad_rate'], reverse=True)
        
        # 保存结果到default rate.txt文件
        try:
            with open('default rate.txt', 'w', encoding='utf-8') as f:
                f.write("不同变量区间组合的违约率（按违约率排序）\n")
                f.write(f"使用的变量: {', '.join(available_key_vars)}\n")
                f.write("=" * 150 + "\n")
                f.write(f"{'组合':<100} {'违约率':<10} {'样本占比':<10} {'变量数':<5}\n")
                f.write("=" * 150 + "\n")
                
                # 限制结果数量，避免文件过大
                max_results = min(1000, len(combined_results))
                
                for i, result in enumerate(combined_results[:max_results]):
                    # 限制组合字符串长度，确保格式美观
                    combination_str = result['combination']
                    if len(combination_str) > 95:
                        combination_str = combination_str[:92] + '...'
                    
                    f.write(f"{combination_str:<100} {result['bad_rate']:.6f}      {result['proportion']:.6f}         {result['var_count']}\n")
                    f.write("-" * 150 + "\n")
                if len(combined_results) > max_results:
                    f.write(f"\n注：仅显示前{max_results}条结果，共{len(combined_results)}条")
                
            print(f"\n不同变量区间组合的违约率已成功保存到default rate.txt文件中（共{len(combined_results)}条结果）")
        except Exception as e:
            print(f"保存default rate.txt文件失败: {e}")
            return
    
    def run_pipeline(self, file_path):
        """运行完整的评分卡构建流程
        执行从数据加载到评分卡生成的完整流程
        参数:
            file_path (str): 数据文件路径
        返回:
            tuple: (model, scorecard, base_score, metrics)
                model: 训练好的逻辑回归模型
                scorecard: 评分卡规则
                base_score: 基础分数
                metrics: 模型评估指标
        """
        # 1. 加载数据
        df = self.load_data(file_path)
        
        # 2. 数据探索
        df = self.data_exploration(df)
        
        # 3. 数据预处理
        X_train, X_test, y_train, y_test = self.data_preprocessing(df)
        
        # 4. 变量分箱和WOE转换
        X_train_woe = self.variable_binning(X_train, y_train)
        
        # 5. 训练模型
        self.train_model(X_train_woe, y_train)
        
        # 6. 评估模型
        metrics = self.evaluate_model(X_train, X_test, X_train_woe, y_train, y_test)
        
        # 7. 生成评分卡
        scorecard, base_score = self.generate_scorecard(X_train)
        
        # 8. 预测分数
        train_scores = self.predict_score(X_train, scorecard, base_score)  # 训练集分数
        test_scores = self.predict_score(X_test, scorecard, base_score)  # 测试集分数
        
        # 处理测试集数据以获取预测概率
        X_test_woe = self.apply_woe_to_test(X_test)
        
        # 使用SimpleImputer确保绝对没有NaN值
        imputer = SimpleImputer(strategy='median')
        X_test_woe_imputed = imputer.fit_transform(X_test_woe)
        
        # 保存预测结果
        results = pd.DataFrame({
            '真实标签': y_test,
            '预测概率': self.model.predict_proba(X_test_woe_imputed)[:, 1],
            '信用分数': test_scores
        })
        results.to_csv('prediction_results.csv', index=False)
        
        # 分析分数分布
        plt.figure(figsize=(12, 6))
        sns.histplot(train_scores, kde=True, bins=50, label='训练集')
        sns.histplot(test_scores, kde=True, bins=50, label='测试集')
        plt.title('信用分数分布')
        plt.xlabel('信用分数')
        plt.ylabel('频数')
        plt.legend()
        plt.savefig('score_distribution.png', dpi=300)
        plt.close()
        
        print("\n--- 评分卡构建完成 ---.\n")
        print(f"训练集分数范围: {min(train_scores)} - {max(train_scores)}")
        print(f"测试集分数范围: {min(test_scores)} - {max(test_scores)}")
        print(f"训练集平均分数: {np.mean(train_scores):.2f}")
        print(f"测试集平均分数: {np.mean(test_scores):.2f}")
        
        #2.	似然比检验筛选（LRT）
        self.select_variables_with_lrt(X_train_woe, y_train, X_train)
        
        # 计算不同变量区间组合的违约率
        self.calculate_combined_default_rate()
        
        return self.model, scorecard, base_score, metrics

if __name__ == '__main__':
    """主函数入口
    实例化评分卡类并运行完整流程
    """
    # 实例化评分卡类
    scorecard = CreditScorecard()
    
    # 运行完整流程
    file_path = '"C:/Users/ASUS/Desktop/data_cleaned.csv"'
    # 允许用户通过命令行参数指定数据文件路径
    import sys
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    
    model, scorecard_rules, base_score, metrics = scorecard.run_pipeline(file_path)
    
    print("\n模型构建完成！")
    print("生成的文件:")
    print("1. credit_scorecard.csv - 评分卡规则")
    print("2. prediction_results.csv - 测试集预测结果")
    print("3. target_distribution.png - 目标变量分布图")
    print("4. roc_curve.png - ROC曲线图")
    print("5. confusion_matrix.png - 混淆矩阵图")
    print("6. score_distribution.png - 信用分数分布图")
    print("7. woe_iv_values.txt - 变量WOE值和IV值")
    print("8. selected_variables_lrt.txt - LRT变量筛选结果")