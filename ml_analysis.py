import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib_venn import venn2, venn3
from itertools import combinations
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import fdrcorrection

# 设置全局绘图风格为CNS级别
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 600

def load_data(feature_file, group_file, feature_map_file):
    """加载特征丰度、分组信息和特征名称对应关系"""
    feature_df = pd.read_csv(feature_file, sep='\t', index_col=0)
    group_df = pd.read_csv(group_file, sep='\t', header=None, names=['Sample', 'Group'])
    feature_map_df = pd.read_csv(feature_map_file, sep='\t', names=['FeatureID', 'BioName'])
    
    common_samples = feature_df.columns.intersection(group_df['Sample'])
    if len(common_samples) == 0:
        raise ValueError("No common samples found between feature and group files.")
    
    feature_df = feature_df[common_samples]
    group_df = group_df[group_df['Sample'].isin(common_samples)]
    
    group_df['Label'] = group_df['Group'].map({group_df['Group'].unique()[0]: 0, group_df['Group'].unique()[1]: 1})
    
    X = feature_df.T
    y = group_df.set_index('Sample').loc[common_samples, 'Label'].values
    feature_names = feature_df.index.tolist()
    
    feature_map = dict(zip(feature_map_df['FeatureID'], feature_map_df['BioName']))
    group_names = group_df['Group'].unique().tolist()
    
    return X, y, feature_names, feature_map, feature_df, group_df, group_names

def plot_feature_boxplot(features, feature_df, group_df, feature_map, output_dir, model_name, top_n, group_names, log_abundance=False):
    """绘制TopN特征的丰度箱型图，支持log10转换"""
    plt.figure(figsize=(12, 6))
    plot_data = []
    
    for feature in features:
        for sample, group in zip(group_df['Sample'], group_df['Group']):
            abundance = feature_df.loc[feature, sample]
            if log_abundance and abundance > 0:
                abundance = np.log10(abundance)
            plot_data.append({
                'BioName': feature_map.get(feature, feature),
                'Abundance': abundance,
                'Group': group
            })
    
    plot_df = pd.DataFrame(plot_data)
    
    sns.boxplot(x='BioName', y='Abundance', hue='Group', data=plot_df, palette='Set2')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Feature')
    plt.ylabel('Log10 Abundance' if log_abundance else 'Abundance')
    plt.title(f'Abundance of Top {top_n} Features for {model_name}')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{model_name}_topN_boxplot.pdf'), format='pdf', dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'{model_name}_topN_boxplot.png'), dpi=600, bbox_inches='tight')
    plt.close()

def evaluate_model(model, X, y, model_name, feature_names, feature_map, feature_df, group_df, output_dir, top_n, group_names, log_abundance=False):
    """评估单个模型，保存ROC、指标、每折数据、所有特征权重和TopN箱型图"""
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    scaler = StandardScaler()
    
    tprs = []
    aucs = []
    mean_fpr = np.linspace(0, 1, 100)
    metrics = {'Accuracy': [], 'Balanced Accuracy': [], 'Precision': [], 'Recall': [], 'F1': [], 'AUC': []}
    fold_metrics = []
    feature_importances = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_test_scaled)
        
        fold_metrics.append({
            'Fold': fold,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1': f1_score(y_test, y_pred),
            'AUC': auc(*roc_curve(y_test, y_prob)[:2])
        })
        
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        metrics['AUC'].append(roc_auc)
        metrics['Accuracy'].append(accuracy_score(y_test, y_pred))
        metrics['Balanced Accuracy'].append(balanced_accuracy_score(y_test, y_pred))
        metrics['Precision'].append(precision_score(y_test, y_pred))
        metrics['Recall'].append(recall_score(y_test, y_pred))
        metrics['F1'].append(f1_score(y_test, y_pred))
        
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        aucs.append(roc_auc)
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_.flatten())
        else:
            perm_importance = permutation_importance(model, X_test_scaled, y_test, n_repeats=10, random_state=42)
            importance = perm_importance.importances_mean
        feature_importances.append(importance)
    
    # 保存每折性能指标
    fold_metrics_df = pd.DataFrame(fold_metrics)
    fold_metrics_df.to_csv(os.path.join(output_dir, f'{model_name}_fold_metrics.tsv'), sep='\t', index=False)
    
    # 计算平均ROC和特征重要性
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = auc(mean_fpr, mean_tpr)
    std_auc = np.std(aucs)
    std_tpr = np.std(tprs, axis=0)
    mean_importance = np.mean(feature_importances, axis=0)
    
    # 绘制ROC曲线
    plt.figure(figsize=(8, 6))
    plt.plot(mean_fpr, mean_tpr, color='b', label=f'Mean ROC (AUC = {mean_auc:.2f} ± {std_auc:.2f})', lw=2)
    plt.fill_between(mean_fpr, mean_tpr - std_tpr, mean_tpr + std_tpr, color='grey', alpha=0.2, label='±1 std. dev.')
    plt.plot([0, 1], [0, 1], linestyle='--', lw=2, color='r', alpha=0.8)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve for {model_name}')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(output_dir, f'{model_name}_ROC.pdf'), format='pdf', dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'{model_name}_ROC.png'), dpi=600, bbox_inches='tight')
    plt.close()
    
    # 保存平均性能指标
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Balanced Accuracy', 'Precision', 'Recall', 'F1', 'AUC'],
        'Mean': [np.mean(metrics[m]) for m in metrics],
        'Std': [np.std(metrics[m]) for m in metrics]
    })
    metrics_df.to_csv(os.path.join(output_dir, f'{model_name}_metrics.tsv'), sep='\t', index=False)
    
    # 保存所有特征权重并计算丰度和统计检验
    sorted_indices = np.argsort(mean_importance)[::-1]
    all_features = []
    top_n_feature_ids = [feature_names[i] for i in sorted_indices[:top_n]]  # 仅用于箱型图
    p_values = []
    
    for i in sorted_indices:
        feature_id = feature_names[i]
        group1_samples = group_df[group_df['Group'] == group_names[0]]['Sample']
        group2_samples = group_df[group_df['Group'] == group_names[1]]['Sample']
        group1_vals = feature_df.loc[feature_id, group1_samples].values
        group2_vals = feature_df.loc[feature_id, group2_samples].values
        stat, p = mannwhitneyu(group1_vals, group2_vals, alternative='two-sided')
        p_values.append(p)
        
        all_features.append({
            'FeatureID': feature_id,
            'BioName': feature_map.get(feature_id, feature_id),
            'Importance': mean_importance[i],
            f'{group_names[0]}_Mean±Std': f"{np.mean(group1_vals):.4f}±{np.std(group1_vals):.4f}",
            f'{group_names[1]}_Mean±Std': f"{np.mean(group2_vals):.4f}±{np.std(group2_vals):.4f}",
            'P_value': p
        })
    
    # FDR校正
    q_values = fdrcorrection(p_values)[1]
    for i, q in enumerate(q_values):
        all_features[i]['Q_value'] = q
    
    all_features_df = pd.DataFrame(all_features)
    all_features_df.to_csv(os.path.join(output_dir, f'{model_name}_all_features.tsv'), sep='\t', index=False)
    
    # 绘制TopN特征箱型图
    plot_feature_boxplot(top_n_feature_ids, feature_df, group_df, feature_map, output_dir, model_name, top_n, group_names, log_abundance)
    
    return metrics, tprs, top_n_feature_ids, mean_auc

def compare_models(metrics_dict, output_dir):
    """比较所有模型的性能，使用柱形图"""
    comparison_dir = os.path.join(output_dir, 'comparison')
    Path(comparison_dir).mkdir(parents=True, exist_ok=True)
    
    # 绘制ROC比较图
    plt.figure(figsize=(10, 8))
    colors = sns.color_palette('husl', len(metrics_dict))
    for i, (model_name, (metrics, tprs, _, _)) in enumerate(metrics_dict.items()):
        plt.plot([0, 1], [0, 1], linestyle='--', lw=2, color='r', alpha=0.8)
        plt.plot(np.linspace(0, 1, 100), np.mean(tprs, axis=0), 
                 color=colors[i], label=f'{model_name} (AUC = {np.mean(metrics["AUC"]):.2f})', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(comparison_dir, 'ROC_comparison.pdf'), format='pdf', dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(comparison_dir, 'ROC_comparison.png'), dpi=600, bbox_inches='tight')
    plt.close()
    
    # 按AUC排序
    sorted_models = sorted(metrics_dict.items(), key=lambda x: np.mean(x[1][0]['AUC']), reverse=True)
    metrics_all = []
    for model_name, (metrics, _, _, _) in sorted_models:
        for metric in ['Accuracy', 'Balanced Accuracy', 'Precision', 'Recall', 'F1', 'AUC']:
            metrics_all.append({
                'Model': model_name,
                'Metric': metric,
                'Mean': np.mean(metrics[metric]),
                'Std': np.std(metrics[metric])
            })
    metrics_df = pd.DataFrame(metrics_all)
    
    # 绘制柱形图
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Metric', y='Mean', hue='Model', data=metrics_df, palette='husl', 
                hue_order=[m[0] for m in sorted_models])
    for i, metric in enumerate(metrics_df['Metric'].unique()):
        for j, model in enumerate([m[0] for m in sorted_models]):
            std = metrics_df[(metrics_df['Metric'] == metric) & (metrics_df['Model'] == model)]['Std'].values[0]
            mean = metrics_df[(metrics_df['Metric'] == metric) & (metrics_df['Model'] == model)]['Mean'].values[0]
            plt.errorbar(i + j*0.15 - 0.3, mean, yerr=std, fmt='none', c='black', capsize=3)
    plt.title('Performance Metrics Comparison')
    plt.ylabel('Score')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.savefig(os.path.join(comparison_dir, 'metrics_barplot.pdf'), format='pdf', dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(comparison_dir, 'metrics_barplot.png'), dpi=600, bbox_inches='tight')
    plt.close()

def venn_analysis(high_auc_models, feature_map, output_dir, group_df, feature_df, group_names):
    """对AUC > 0.95模型的Top50特征进行韦恩图分析"""
    comparison_dir = os.path.join(output_dir, 'comparison')
    Path(comparison_dir).mkdir(parents=True, exist_ok=True)
    
    top_n_venn = 50  # 单独设置Top50特征用于Venn分析
    
    if len(high_auc_models) < 2:
        print("Fewer than 2 models with AUC > 0.95, skipping Venn diagram.")
        return None
    
    feature_sets = {name: set(features[:top_n_venn]) for name, (_, _, features, _) in high_auc_models.items()}
    common_features = set.intersection(*feature_sets.values())
    
    if common_features:
        common_features_data = []
        p_values = []
        for feature in common_features:
            group1_samples = group_df[group_df['Group'] == group_names[0]]['Sample']
            group2_samples = group_df[group_df['Group'] == group_names[1]]['Sample']
            group1_vals = feature_df.loc[feature, group1_samples].values
            group2_vals = feature_df.loc[feature, group2_samples].values
            stat, p = mannwhitneyu(group1_vals, group2_vals, alternative='two-sided')
            p_values.append(p)
            
            common_features_data.append({
                'FeatureID': feature,
                'BioName': feature_map.get(feature, feature),
                f'{group_names[0]}_Mean±Std': f"{np.mean(group1_vals):.4f}±{np.std(group1_vals):.4f}",
                f'{group_names[1]}_Mean±Std': f"{np.mean(group2_vals):.4f}±{np.std(group2_vals):.4f}",
                'P_value': p
            })
        
        q_values = fdrcorrection(p_values)[1]
        for i, q in enumerate(q_values):
            common_features_data[i]['Q_value'] = q
        
        common_df = pd.DataFrame(common_features_data)
        common_df.to_csv(os.path.join(comparison_dir, 'common_top50_features.tsv'), sep='\t', index=False)
    
    plt.figure(figsize=(8, 6))
    if len(high_auc_models) == 2:
        venn2([feature_sets[name] for name in feature_sets], set_labels=list(feature_sets.keys()))
    elif len(high_auc_models) == 3:
        venn3([feature_sets[name] for name in feature_sets], set_labels=list(feature_sets.keys()))
    else:
        print("Venn diagram for >3 sets is simplified.")
        for combo in combinations(feature_sets.keys(), 2):
            plt.text(0.5, 0.5, f"{combo[0]} ∩ {combo[1]}: {len(feature_sets[combo[0]] & feature_sets[combo[1]])}",
                     ha='center', va='center')
    
    plt.title('Venn Diagram of Top50 Features (AUC > 0.95)')
    plt.savefig(os.path.join(comparison_dir, 'venn_diagram.pdf'), format='pdf', dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(comparison_dir, 'venn_diagram.png'), dpi=600, bbox_inches='tight')
    plt.close()
    
    return common_features

def plot_common_features_boxplot(common_features, feature_df, group_df, feature_map, output_dir, group_names, log_abundance=False):
    """绘制共有Top50特征的丰度箱型图，支持log10转换"""
    comparison_dir = os.path.join(output_dir, 'comparison')
    Path(comparison_dir).mkdir(parents=True, exist_ok=True)
    
    if not common_features:
        print("No common features to plot.")
        return
    
    plt.figure(figsize=(12, 6))
    plot_data = []
    
    for feature in common_features:
        for sample, group in zip(group_df['Sample'], group_df['Group']):
            abundance = feature_df.loc[feature, sample]
            if log_abundance and abundance > 0:
                abundance = np.log10(abundance)
            plot_data.append({
                'BioName': feature_map.get(feature, feature),
                'Abundance': abundance,
                'Group': group
            })
    
    plot_df = pd.DataFrame(plot_data)
    
    sns.boxplot(x='BioName', y='Abundance', hue='Group', data=plot_df, palette='Set2')
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Feature')
    plt.ylabel('Log10 Abundance' if log_abundance else 'Abundance')
    plt.title('Abundance of Common Top50 Features by Group')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir, 'common_features_boxplot.pdf'), format='pdf', dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(comparison_dir, 'common_features_boxplot.png'), dpi=600, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Machine Learning Analysis with Cross-Validation and Feature Analysis')
    parser.add_argument('--feature_file', required=True, help='Path to feature abundance TSV file')
    parser.add_argument('--group_file', required=True, help='Path to group information TSV file')
    parser.add_argument('--feature_map', required=True, help='Path to feature name mapping TSV file')
    parser.add_argument('--output_dir', default='result', help='Output directory for results')
    parser.add_argument('--top_n', type=int, default=10, help='Number of top features to output for boxplot')
    parser.add_argument('--log_abundance', action='store_true', help='Apply log10 transformation to abundance data in boxplots')
    args = parser.parse_args()
    
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    X, y, feature_names, feature_map, feature_df, group_df, group_names = load_data(
        args.feature_file, args.group_file, args.feature_map
    )
    
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        'LogisticRegression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'SVM': SVC(probability=True, class_weight='balanced', random_state=42),
        'LASSO': LogisticRegression(penalty='l1', solver='liblinear', max_iter=1000, class_weight='balanced', random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', scale_pos_weight=len(y)/sum(y)-1, random_state=42)
    }
    
    metrics_dict = {}
    high_auc_models = {}
    
    for model_name, model in models.items():
        print(f"Evaluating {model_name}...")
        model_dir = os.path.join(args.output_dir, model_name)
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        
        metrics, tprs, top_n_features, mean_auc = evaluate_model(
            model, X.values, y, model_name, feature_names, feature_map, feature_df, group_df,
            model_dir, args.top_n, group_names, args.log_abundance
        )
        metrics_dict[model_name] = (metrics, tprs, top_n_features, mean_auc)
        if mean_auc > 0.95:
            high_auc_models[model_name] = (metrics, tprs, top_n_features, mean_auc)
    
    compare_models(metrics_dict, args.output_dir)
    
    common_features = venn_analysis(high_auc_models, feature_map, args.output_dir, group_df, feature_df, group_names)
    plot_common_features_boxplot(common_features, feature_df, group_df, feature_map, args.output_dir, group_names, args.log_abundance)
    
    print(f"Results saved to {args.output_dir}")

if __name__ == '__main__':
    main()
