import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from mrmr import mrmr_classif
from pathlib import Path
import logging
import matplotlib.pyplot as plt
import seaborn as sns

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def mrmr_analysis(X, y, feature_map, output_dir, top_n=20, cv_folds=5, cv_repeats=10):
    """
    使用 MRMR 进行特征选择，评估不同特征数量下逻辑回归模型的性能，绘制 ROC-AUC 图，
    输出各特征数下的平均 AUC 值到 TSV 表格。

    参数:
    X (DataFrame): 代谢组学特征数据，行：特征，列：样本。
    y (Series): 二分类目标变量，索引：样本 ID，值为 0/1（NGR=0, GR=1）。
    feature_map (DataFrame): 特征 ID 到名称的映射，包含 'MetaboliteID' 和 'Name' 列。
    output_dir (str): 输出文件保存目录。
    top_n (int): 最大特征数量，默认为 20。
    cv_folds (int): 交叉验证折数，默认为 5。
    cv_repeats (int): 交叉验证重复次数，默认为 10。

    返回:
    summary_n_features (DataFrame): 不同特征数量下模型性能的汇总结果。
    """
    # 定义输出文件路径
    result_file = os.path.join(output_dir, 'summary_n_features_metab_mrmr.pkl')
    feature_file = os.path.join(output_dir, 'selected_features_metab_mrmr.tsv')
    auc_file = os.path.join(output_dir, 'auc_by_n_features.tsv')
    plot_file = os.path.join(output_dir, 'roc_auc_vs_n_features.pdf')

    # 检查是否加载已有结果
    if os.path.exists(result_file):
        try:
            summary_n_features = pd.read_pickle(result_file)
            logger.info(f"Loaded existing results from {result_file}")
        except Exception as e:
            logger.warning(f"Failed to load {result_file}: {e}. Recalculating.")
            summary_n_features = None
    else:
        summary_n_features = None

    if summary_n_features is None:
        # 初始化交叉验证
        cv = RepeatedStratifiedKFold(n_splits=cv_folds, n_repeats=cv_repeats, random_state=42)
        model = LogisticRegression(random_state=42, solver='liblinear')
        scoring = ['precision', 'recall', 'f1', 'balanced_accuracy', 'roc_auc']

        # 对齐样本索引
        in_both = y.index.intersection(X.columns)
        if len(in_both) < cv_folds:
            raise ValueError(f"Too few samples ({len(in_both)}) for {cv_folds}-fold CV.")
        _X = X[in_both].T  # 转置：行是样本，列是特征
        _y = y[in_both]

        # 数据验证
        logger.info(f"X shape: {_X.shape}, y shape: {_y.shape}")
        if _X.isna().any().any():
            logger.warning("X contains missing values. Filling with mean.")
            _X = _X.fillna(_X.mean())
        if _y.isna().any():
            raise ValueError("y contains missing values.")
        if not np.issubdtype(_X.values.dtype, np.number):
            raise ValueError("X contains non-numeric values.")
        zero_variance_features = _X.columns[_X.var() == 0]
        if zero_variance_features.any():
            logger.warning(f"Removing {len(zero_variance_features)} zero-variance features: {zero_variance_features.tolist()}")
            _X = _X.drop(columns=zero_variance_features)

        # 检查目标变量分布
        class_counts = _y.value_counts()
        logger.info(f"Class distribution: {class_counts.to_dict()}")
        if class_counts.min() < cv_folds:
            logger.warning(f"Class imbalance (min {class_counts.min()} samples). Results may be unstable.")

        summary = []
        selected_features_all = []
        for n_features in range(1, min(top_n + 1, _X.shape[1] + 1)):
            logger.info(f"Evaluating with {n_features} features")
            try:
                # MRMR 特征选择
                selected_features = mrmr_classif(_X, _y, K=n_features)
                if not selected_features:
                    logger.warning(f"No features selected for n={n_features}. Skipping.")
                    continue
                _X_mrmr = _X[selected_features]

                # 交叉验证
                scores = cross_validate(model, _X_mrmr, _y, scoring=scoring, cv=cv, n_jobs=-1)
                scores['n_features'] = n_features
                scores['test_case'] = 'GR_vs_NGR'
                scores['n_observations'] = _X.shape[0]
                results = pd.DataFrame(scores)
                summary.append(results)

                # 记录选中的特征
                feature_names = feature_map.set_index('MetaboliteID').loc[selected_features, 'Name'].tolist()
                selected_features_all.append({
                    'n_features': n_features,
                    'selected_features': selected_features,
                    'feature_names': feature_names
                })
            except Exception as e:
                logger.error(f"MRMR failed for {n_features} features: {e}. Skipping.")
                continue

        # 合并性能结果
        if not summary:
            logger.error("No results generated after MRMR attempts. Check data or library version.")
            return None
        summary_n_features = pd.concat(summary, ignore_index=True)

        # 保存性能结果
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        summary_n_features.to_pickle(result_file)
        logger.info(f"Performance results saved to {result_file}")

        # 保存选中的特征
        feature_df = pd.DataFrame([
            {
                'n_features': record['n_features'],
                'MetaboliteID': met_id,
                'Name': name
            }
            for record in selected_features_all
            for met_id, name in zip(record['selected_features'], record['feature_names'])
        ])
        feature_df.to_csv(feature_file, sep='\t', index=False)
        logger.info(f"Selected features saved to {feature_file}")

        # 保存各特征数的平均 AUC 值
        auc_summary = summary_n_features.groupby('n_features')['test_roc_auc'].mean().reset_index()
        auc_summary.columns = ['n_features', 'mean_test_roc_auc']
        auc_summary.to_csv(auc_file, sep='\t', index=False)
        logger.info(f"AUC values by n_features saved to {auc_file}")

    # 绘制 ROC-AUC vs 特征数量图
    try:
        plt.figure(figsize=(5, 5))
        sns.lineplot(x='n_features', y='test_roc_auc', hue='test_case', data=summary_n_features)
        plt.ylim([0.5, 1])
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        plt.title('Number of Features vs. ROC-AUC', fontsize=12)
        plt.xlabel('Number of features', fontsize=12)
        plt.ylabel('ROC-AUC', fontsize=12)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.tight_layout()
        plt.savefig(plot_file, format='pdf', bbox_inches='tight')
        plt.close()
        logger.info(f"ROC-AUC plot saved to {plot_file}")
    except Exception as e:
        logger.error(f"Failed to generate ROC-AUC plot: {e}")

    return summary_n_features

def main():
    parser = argparse.ArgumentParser(description='MRMR Feature Selection for Metabolomics Data')
    parser.add_argument('--feature_file', required=True, help='Path to feature data file (TSV, e.g., diff.metab.tsv)')
    parser.add_argument('--group_file', required=True, help='Path to group file with binary labels (TSV, e.g., group.tsv)')
    parser.add_argument('--output_dir', required=True, help='Directory to save output files (e.g., result)')
    parser.add_argument('--feature_map', required=True, help='Path to feature name mapping file (TSV, e.g., diff.metab.name)')
    parser.add_argument('--top_n', type=int, default=20, help='Maximum number of features to evaluate (default: 20)')
    args = parser.parse_args()

    # 读取特征数据
    try:
        X = pd.read_csv(args.feature_file, sep='\t', index_col=0)
    except Exception as e:
        raise ValueError(f"Failed to read feature file {args.feature_file}: {e}")

    # 读取分组数据
    try:
        group_data = pd.read_csv(args.group_file, sep='\t')
        if 'SampleID' not in group_data.columns or 'Group' not in group_data.columns:
            raise ValueError("group.tsv must contain 'SampleID' and 'Group' columns.")
        unique_groups = group_data['Group'].dropna().unique()
        if set(unique_groups) != {'GR', 'NGR'}:
            raise ValueError(f"Group column must contain only 'GR' and 'NGR'. Found: {unique_groups}")
        y = group_data.set_index('SampleID')['Group'].map({'NGR': 0, 'GR': 1})
        if y.isna().any():
            raise ValueError("Group column contains missing or invalid values after mapping.")
    except Exception as e:
        raise ValueError(f"Failed to read or process group file {args.group_file}: {e}")

    # 读取特征映射
    try:
        feature_map = pd.read_csv(args.feature_map, sep='\t')
        if 'MetaboliteID' not in feature_map.columns or 'Name' not in feature_map.columns:
            raise ValueError("Feature map must contain 'MetaboliteID' and 'Name' columns.")
    except Exception as e:
        raise ValueError(f"Failed to read feature map file {args.feature_map}: {e}")

    # 执行 MRMR 分析
    summary_n_features = mrmr_analysis(
        X=X,
        y=y,
        feature_map=feature_map,
        output_dir=args.output_dir,
        top_n=args.top_n,
        cv_folds=5,
        cv_repeats=10
    )

    if summary_n_features is None:
        logger.error("MRMR analysis failed. No results generated.")
    else:
        logger.info("MRMR analysis completed.")

if __name__ == '__main__':
    main()
