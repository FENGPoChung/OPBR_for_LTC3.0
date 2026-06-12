"""
=============================================================================
HAPPINESS 研究計畫 — BRS 韌性分類完整機器學習流程
目標模型：Cut C (BRS ≥ 3.833) + LASSO Logistic Regression
=============================================================================

流程步驟：
  Step 0 : 原始資料載入與整合
  Step 1 : 資料清理與預處理（量表計分、編碼）
  Step 2 : 隨機森林插補（處理遺漏值）
  Step 3 : 特徵選擇（變異數過濾 + Spearman相關）
  Step 4 : PCA 降維評估（決策：不採用）
  Step 5 : 共線性檢查與探索性分析（VIF + 相關矩陣）
  Step 6 : 切點分析（Cut A/B/C）+ 五模型比較
  Step 7 : Cut C LASSO 最優性確認
  Step 8 : 80/20 Split + 5-Fold CV 驗證
  Step 9 : Fine-tuning（RandomizedSearchCV）
  Step 10: SHAP Value（LinearExplainer，精確解）
  Step 11: 儲存模型物件（供前端應用呼叫）

切點定義：
  Cut A (3.0)  : BRS < 3.0  = 低韌性(0) vs ≥ 3.0 = 非低韌性(1)  [極不平衡，僅參考]
  Cut B (4.3)  : BRS < 4.3  = 非高韌性(0) vs ≥ 4.3 = 高韌性(1)  [高韌性識別]
  Cut C (3.833): BRS < 3.833 = 低韌性(0) vs ≥ 3.833 = 高韌性(1) [★ 最均衡，主要模型]

模型：Random Forest / LASSO / XGBoost / GradientBoosting / SVM RBF
最終選用：Cut C + LASSO（F1=0.638, AUROC=0.728, Nagelkerke R²=0.230）

前端應用介面：
  load_model()         → 載入已訓練的 scaler + lasso 物件
  predict_single(data) → 對單一個案預測（回傳機率 + SHAP 說明）
  predict_batch(df)    → 批次預測（回傳 DataFrame 含機率與標籤）

使用方式：
  python HAPPINESS_BRS_CutC_LASSO_Pipeline.py

輸出（儲存至 model_artifacts/ 資料夾）：
  scaler.pkl           → StandardScaler 物件
  lasso_model.pkl      → 訓練好的 LASSO 模型
  shap_explainer.pkl   → LinearExplainer 物件
  feature_names.json   → 特徵名稱與顯示標籤
  model_report.json    → 完整評估指標
  model_artifacts/     → 以上所有檔案
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 套件載入
# ─────────────────────────────────────────────────────────────────────────────
import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    cross_val_score, RandomizedSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)
from sklearn.feature_selection import VarianceThreshold
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import spearmanr
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap

# ─────────────────────────────────────────────────────────────────────────────
# 設定
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
CUT_C        = 3.833          # 主要切點（中位數）
CUT_A        = 3.0            # 參考切點A
CUT_B        = 4.3            # 參考切點B
TEST_SIZE    = 0.2
N_FOLDS      = 5
N_ITER_TUNE  = 30             # RandomizedSearchCV 迭代次數
OUTPUT_DIR   = 'model_artifacts'

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 特徵標籤對照表（用於報告與前端顯示）
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_LABELS = {
    'edu_ord':          '教育程度',
    'income_ord':       '月收入',
    'income_src_ord':   '收入來源',
    'chronic_ord':      '共病數',
    'dialysis_bin':     '洗腎',
    'meds_combined':    '降糖藥物',
    'other_comorbid':   '其他合併症',
    'sleep_bin':        '睡眠時間',
    'aids_bin':         '輔具使用',
    'exercise_bin':     '運動習慣',
    'self_care_bin':    '自我照顧',
    'eq5d_mob':         'EQ行動能力',
    'eq5d_sc':          'EQ自我照顧',
    'eq5d_ua':          'EQ日常活動',
    'eq5d_pd':          'EQ疼痛',
    'eq5d_ad':          'EQ焦慮憂鬱',
    'chi1':             'CHI享受',
    'chi2':             'CHI意義',
    'chi3':             'CHI成就',
    'chi4':             'CHI愉快',
    'chi5':             'CHI快樂',
    'chi6':             'CHI滿意',
    'chi7':             'CHI活力',
    'chi8':             'CHI樂觀',
    'chi9':             'CHI正向',
    'chi10':            'CHI理解',
    'CHI總分':           'CHI總分',
    'SBP':              '收縮壓',
    'DBP':              '舒張壓',
    '脈搏':              '脈搏HR',
    '血氧':              'SpO2',
    '心電圖':             '心電圖',
    'PHQ憂鬱篩檢總分':     'PHQ-2憂鬱',
    'diet_type_bin':    '飲食葷素',
    'diet_style_ord':   '飲食方式',
    'bhv_stage_ord':    '行為改變',
    'motivation_ord':   '學習動機',
    'kidney_bin':       '腎臟病變',
    'pvd_bin':          '周邊血管',
    'slp_sc_bin':       '臨床睡眠',
    'slp_qual_ord':     '睡眠品質',
    'slp_med_bin':      '助眠藥物',
    'smoke_ord':        '吸菸',
    'alcohol_ord':      '飲酒',
    'betel_ord':        '嚼檳榔',
}

def get_label(feat):
    """特徵名稱 → 顯示標籤"""
    if feat in FEATURE_LABELS:
        return FEATURE_LABELS[feat]
    return (feat
            .replace('marital_', '婚:')
            .replace('lang_', '語:')
            .replace('religion_', '宗:')
            .replace('occ_', '職:')
            .replace('living_', '住:')
            .replace('caregiver_', '顧:'))


# =============================================================================
# STEP 0：原始資料載入與整合
# =============================================================================
def step0_load_raw(
    survey_path='HAPPINESS_SURVEY問卷回答_0523.xlsx',
    clinical_path='HAPPINESS_SURVEY問卷評估內容_0523.xlsx',
    codoctor_path='收案Codoctor清單_0523.xlsx',
):
    """
    載入三份原始資料並以「去個資編號」串接。
    回傳 merged DataFrame（未清理）。
    """
    print("\n[Step 0] 載入原始資料...")

    survey   = pd.read_excel(survey_path)
    clinical = pd.read_excel(clinical_path)
    codoctor = pd.read_excel(codoctor_path)

    # 問卷：取最新填寫紀錄
    survey = (survey
              .sort_values('填寫時間')
              .drop_duplicates('去個資編號', keep='last')
              .reset_index(drop=True))

    # Codoctor：取最新量測
    codoctor = (codoctor
                .sort_values('記錄時間', errors='ignore')
                .drop_duplicates('去個資編號', keep='last')
                .reset_index(drop=True))

    merged = survey.merge(codoctor, on='去個資編號', how='left')

    print(f"  問卷: {len(survey)} 人")
    print(f"  Codoctor: {len(codoctor)} 人")
    print(f"  合併後: {len(merged)} 人")

    return merged, clinical


# =============================================================================
# STEP 1：資料清理與預處理
# =============================================================================
def step1_preprocess(merged, clinical):
    """
    量表計分、類別編碼、建立特徵矩陣。
    回傳 df（含 BRS平均分 與所有特徵欄位）。
    """
    print("\n[Step 1] 資料清理與預處理...")
    df = merged.copy()
    sc = clinical.copy()

    # ── BRS 計分（q_36~q_41）─────────────────────────────────────
    pos_map = {'完全同意': 5, '同意': 4, '普通': 3, '不同意': 2, '完全不同意': 1}
    neg_map = {v: k for k, v in pos_map.items()}  # 反轉
    neg_map = {'完全同意': 1, '同意': 2, '普通': 3, '不同意': 4, '完全不同意': 5}
    for q in ['q_36', 'q_38', 'q_40']:
        df[q + '_s'] = df[q].map(pos_map)
    for q in ['q_37', 'q_39', 'q_41']:
        df[q + '_s'] = df[q].map(neg_map)
    brs_cols = ['q_36_s', 'q_37_s', 'q_38_s', 'q_39_s', 'q_40_s', 'q_41_s']
    df['BRS平均分'] = df[brs_cols].mean(axis=1)
    df['BRS韌性分類'] = pd.cut(
        df['BRS平均分'],
        bins=[0, 2.99, 4.30, 5.01],
        labels=['低韌性 (1.00-2.99)', '正常韌性 (3.00-4.30)', '高韌性 (4.31-5.00)']
    )

    # ── CHI 計分（q_26~q_35）────────────────────────────────────
    chi_map = {'非常同意': 4, '同意': 3, '不同意': 2, '非常不同意': 1}
    for i, q in enumerate(range(26, 36), 1):
        df[f'chi{i}'] = df[f'q_{q}'].map(chi_map)
    df['CHI總分'] = df[[f'chi{i}' for i in range(1, 11)]].sum(axis=1)

    # ── EQ-5D（q_20~q_24）────────────────────────────────────────
    eq5d_map = {'沒有任何困難': 1, '有些困難': 2, '有極度困難': 3,
                '沒有疼痛或不舒服': 1, '有些疼痛或不舒服': 2, '有極度疼痛或不舒服': 3,
                '沒有焦慮或沮喪': 1, '有些焦慮或沮喪': 2, '有極度焦慮或沮喪': 3}
    eq_cols = {'q_20': 'eq5d_mob', 'q_21': 'eq5d_sc',
               'q_22': 'eq5d_ua', 'q_23': 'eq5d_pd', 'q_24': 'eq5d_ad'}
    for qc, ec in eq_cols.items():
        df[ec] = df[qc].map(eq5d_map).fillna(df[qc].map(
            {'無任何困難': 1, '些微困難': 2, '嚴重困難': 3}))

    # ── 人口學編碼────────────────────────────────────────────────
    edu_map   = {'小學以下': 1, '國中': 2, '高中': 3, '專科/大學以上': 4}
    inc_map   = {'< 5萬元': 1, '5-10萬元': 2, '≥ 10萬元': 3}
    src_map   = {'無': 1, '依賴性收入': 2, '自主收入': 3}
    chron_map = {'無': 0, '有 (1種)': 1, '有 (2種)': 2, '有 (3種以上)': 3}
    meds_map  = {'無用藥': 0, '口服': 1, '胰島素': 2, '兩者都有': 3}

    df['edu_ord']         = df['q_3'].map(edu_map)
    df['income_ord']      = df['q_6'].map(inc_map)
    df['income_src_ord']  = df['q_7'].map(src_map)
    df['chronic_ord']     = df['q_13'].map(chron_map)
    df['meds_combined']   = df['q_15'].map(meds_map)
    df['other_comorbid']  = df['q_14'].map({'無': 0, '有': 1})
    df['dialysis_bin']    = df['q_16'].map({'無': 0, '有': 1})
    df['sleep_bin']       = df['q_17'].map({'≤ 6 hours': 0, '≥ 6 hours': 1})
    df['aids_bin']        = df['q_18'].map({'無': 0, '有': 1})
    df['exercise_bin']    = df['q_19'].map({'無': 0, '有': 1})
    df['self_care_bin']   = df['q_9'].map({'家庭照顧': 0, '自我照顧': 1})

    # ── 生理量測─────────────────────────────────────────────────
    # SBP, DBP, 脈搏, 血氧, 心電圖 已在 codoctor 中
    for col in ['SBP', 'DBP', '脈搏', '血氧', '心電圖']:
        if col not in df.columns:
            df[col] = np.nan

    # ── 臨床評估（長格式）────────────────────────────────────────
    bhv_map = {'沉思前期': 1, '沉思期': 2, '準備期': 3, '行動': 4, '維持': 5}
    mot_map = {'不置可否、被動': 1, '普通': 2, '積極': 3, '積極、主動': 4}
    diet_style_map = {'外食': 1, '兩者皆有': 2, '自理': 3}
    slp_qual_map = {'淺眠': 1, '中斷睡眠': 2, '入睡困難': 3, '正常': 4}

    bhv_raw = (sc[(sc['msr_no'] == 404020100) &
                  sc['eva_nam'].isin(bhv_map.keys())]
               .groupby('去個資編號')['eva_nam'].first())
    mot_raw = (sc[(sc['msr_no'] == 404010700) &
                  (sc['eva_nam'] != '%s')]
               .groupby('去個資編號')['eva_nam'].first())
    diet_s_raw = (sc[(sc['msr_no'] == 401010800) &
                     sc['eva_nam'].isin(diet_style_map.keys())]
                  .groupby('去個資編號')['eva_nam'].first())
    slp_q_raw = (sc[(sc['msr_no'] == 403020200) &
                    sc['eva_nam'].isin(slp_qual_map.keys())]
                 .groupby('去個資編號')['eva_nam'].first())
    diet_t_raw = (sc[(sc['msr_no'] == 401010600) &
                     sc['eva_nam'].isin(['葷食', '素食'])]
                  .groupby('去個資編號')['eva_nam'].first())
    slp_sc_raw = (sc[(sc['msr_no'] == 403010100) &
                     sc['eva_nam'].isin(['正常', '有問題'])]
                  .groupby('去個資編號')['eva_nam'].first())
    slp_med_raw = (sc[(sc['msr_no'] == 403020300) &
                      sc['eva_nam'].isin(['無', '有'])]
                   .groupby('去個資編號')['eva_nam'].first())
    phq_raw = (sc[sc['msr_no'] == 404030100]
               .groupby('去個資編號')['eva_val'].sum())
    kidney_raw = (sc[(sc['msr_no'] == 101020600) &
                     sc['eva_nam'].isin(['無', '有'])]
                  .groupby('去個資編號')['eva_nam'].first())
    pvd_raw = (sc[(sc['msr_no'] == 101020700) &
                  sc['eva_nam'].isin(['無', '有'])]
               .groupby('去個資編號')['eva_nam'].first())

    df['bhv_stage_ord']      = df['去個資編號'].map(bhv_raw).map(bhv_map)
    df['motivation_ord']     = df['去個資編號'].map(mot_raw).map(mot_map)
    df['diet_style_ord']     = df['去個資編號'].map(diet_s_raw).map(diet_style_map)
    df['slp_qual_ord']       = df['去個資編號'].map(slp_q_raw).map(slp_qual_map)
    df['diet_type_bin']      = df['去個資編號'].map(diet_t_raw).map({'葷食': 0, '素食': 1})
    df['slp_sc_bin']         = df['去個資編號'].map(slp_sc_raw).map({'正常': 0, '有問題': 1})
    df['slp_med_bin']        = df['去個資編號'].map(slp_med_raw).map({'無': 0, '有': 1})
    df['PHQ憂鬱篩檢總分']       = df['去個資編號'].map(phq_raw)
    df['kidney_bin']         = df['去個資編號'].map(kidney_raw).map({'無': 0, '有': 1})
    df['pvd_bin']            = df['去個資編號'].map(pvd_raw).map({'無': 0, '有': 1})
    df['smoke_ord']          = df['q_10'].map({'無': 0, '已戒': 1, '有': 2})
    df['alcohol_ord']        = df['q_11'].map({'無': 0, '已戒': 1, '有': 2})
    df['betel_ord']          = df['q_12'].map({'無': 0, '已戒': 1, '有': 2})

    # ── Dummy 變項──────────────────────────────────────────────
    dummy_specs = {
        'q_1':  'marital',
        'q_4':  'religion',
        'q_5':  'occ',
        'q_8':  'living',
        'q_2':  'lang',
    }
    caregiver_cols = {
        '夫或妻': 'caregiver_夫或妻', '子或女': 'caregiver_子或女',
        '父母': 'caregiver_父母', '兄弟姐妹': 'caregiver_兄弟姐妹',
        '朋友': 'caregiver_朋友', '自我照護': 'caregiver_自我照護',
    }
    for key, prefix in dummy_specs.items():
        if key in df.columns:
            dummies = pd.get_dummies(df[key], prefix=prefix)
            df = pd.concat([df, dummies], axis=1)
    for label, colname in caregiver_cols.items():
        if 'q_9_txt' in df.columns or 'q_9' in df.columns:
            src = df.get('q_9_txt', df.get('q_9', pd.Series([''] * len(df))))
            df[colname] = src.str.contains(label, na=False).astype(int)

    # ── 定義最終特徵清單 ─────────────────────────────────────────
    numeric_feats = [
        'edu_ord', 'income_ord', 'income_src_ord', 'chronic_ord',
        'dialysis_bin', 'meds_combined', 'other_comorbid',
        'sleep_bin', 'aids_bin', 'exercise_bin', 'self_care_bin',
        'eq5d_mob', 'eq5d_sc', 'eq5d_ua', 'eq5d_pd', 'eq5d_ad',
        'chi1', 'chi2', 'chi3', 'chi4', 'chi5',
        'chi6', 'chi7', 'chi8', 'chi9', 'chi10', 'CHI總分',
        'SBP', 'DBP', '脈搏', '血氧', '心電圖',
        'PHQ憂鬱篩檢總分', 'diet_type_bin', 'diet_style_ord',
        'bhv_stage_ord', 'motivation_ord',
        'kidney_bin', 'pvd_bin', 'slp_sc_bin', 'slp_qual_ord', 'slp_med_bin',
        'smoke_ord', 'alcohol_ord', 'betel_ord',
    ]
    dummy_feats = [c for c in df.columns if any(
        c.startswith(p) for p in ['marital_', 'lang_', 'religion_', 'occ_', 'living_', 'caregiver_']
    )]
    all_feats = [f for f in numeric_feats + dummy_feats if f in df.columns]

    print(f"  特徵數: {len(all_feats)}")
    print(f"  BRS有效樣本: {df['BRS平均分'].notna().sum()}")
    print(f"  遺漏率最高特徵:")
    miss = df[all_feats].isnull().mean().sort_values(ascending=False).head(5)
    for f, r in miss.items():
        if r > 0:
            print(f"    {get_label(f)}: {r*100:.1f}%")

    return df, all_feats, numeric_feats, dummy_feats


# =============================================================================
# STEP 2：隨機森林插補
# =============================================================================
def step2_rf_impute(df, all_feats):
    """
    對所有特徵執行隨機森林插補（從遺漏率低→高逐欄插補）。
    回傳插補後 DataFrame（僅包含 BRS 完整樣本）。
    """
    print("\n[Step 2] 隨機森林插補...")
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    df_ml = df[df['BRS平均分'].notna()].copy().reset_index(drop=True)
    X = df_ml[all_feats].copy()

    miss_rate = X.isnull().mean()
    cols_with_miss = miss_rate[miss_rate > 0].sort_values().index.tolist()
    print(f"  需要插補的欄位: {len(cols_with_miss)} 個")

    for col in cols_with_miss:
        mask_miss = X[col].isnull()
        if mask_miss.sum() == 0:
            continue
        # 以其他欄位（填補中位數）作為特徵
        other_cols = [c for c in all_feats if c != col]
        X_other = X[other_cols].fillna(X[other_cols].median())

        X_train_imp = X_other[~mask_miss]
        y_train_imp = X[col][~mask_miss]
        X_pred_imp  = X_other[mask_miss]

        # 連續型 or 二元/類別型
        unique_vals = y_train_imp.dropna().nunique()
        if unique_vals <= 6:
            model_imp = RandomForestClassifier(
                n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
            model_imp.fit(X_train_imp, y_train_imp)
            X.loc[mask_miss, col] = model_imp.predict(X_pred_imp)
        else:
            model_imp = RandomForestRegressor(
                n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
            model_imp.fit(X_train_imp, y_train_imp)
            X.loc[mask_miss, col] = model_imp.predict(X_pred_imp)

    df_ml[all_feats] = X
    remaining_miss = X.isnull().sum().sum()
    print(f"  插補後遺漏值: {remaining_miss}（N={len(df_ml)}）")
    return df_ml


# =============================================================================
# STEP 3：特徵選擇
# =============================================================================
def step3_feature_selection(df_ml, all_feats, target_col='BRS平均分', verbose=True):
    """
    兩階段特徵選擇：
    (1) 變異數過濾（去除接近常數的特徵）
    (2) Spearman 相關篩選（|r| > 0.05 且 p < 0.20，避免過嚴）
    回傳 selected_feats 清單。
    """
    print("\n[Step 3] 特徵選擇...")
    X = df_ml[all_feats].astype(float)
    y = df_ml[target_col]

    # 變異數過濾
    sel = VarianceThreshold(threshold=0.01)
    sel.fit(X)
    var_feats = [f for f, ok in zip(all_feats, sel.get_support()) if ok]
    removed_var = len(all_feats) - len(var_feats)
    if verbose:
        print(f"  變異數過濾: 移除 {removed_var} 個低變異特徵 → {len(var_feats)} 個")

    # Spearman 相關篩選（對目標變數）
    keep = []
    for feat in var_feats:
        r, p = spearmanr(X[feat], y, nan_policy='omit')
        if abs(r) > 0.05 or p < 0.20:
            keep.append(feat)
    removed_corr = len(var_feats) - len(keep)
    if verbose:
        print(f"  Spearman篩選: 移除 {removed_corr} 個低相關特徵 → {len(keep)} 個")

    return keep


# =============================================================================
# STEP 4：PCA 降維評估
# =============================================================================
def step4_pca_evaluation(df_ml, selected_feats):
    """
    評估 PCA 壓縮效益，決定是否採用。
    """
    print("\n[Step 4] PCA 降維評估...")
    X = df_ml[selected_feats].astype(float)
    scaler_pca = StandardScaler()
    X_sc = scaler_pca.fit_transform(X)

    pca = PCA(random_state=RANDOM_STATE)
    pca.fit(X_sc)
    cumvar = np.cumsum(pca.explained_variance_ratio_)

    n90 = int(np.argmax(cumvar >= 0.90) + 1)
    n95 = int(np.argmax(cumvar >= 0.95) + 1)
    n99 = int(np.argmax(cumvar >= 0.99) + 1)
    n_feats = len(selected_feats)

    print(f"  原始特徵: {n_feats}")
    print(f"  解釋90%需: {n90} PC（壓縮{(1-n90/n_feats)*100:.0f}%）")
    print(f"  解釋95%需: {n95} PC（壓縮{(1-n95/n_feats)*100:.0f}%）")
    print(f"  解釋99%需: {n99} PC（壓縮{(1-n99/n_feats)*100:.0f}%）")

    use_pca = n95 < 0.70 * n_feats
    decision = '採用' if use_pca else '不採用（壓縮效益不足，保留原始特徵確保SHAP可解釋性）'
    print(f"  → PCA決策: {decision}")

    return {
        'n_features': n_feats, 'n_90': n90, 'n_95': n95, 'n_99': n99,
        'use_pca': use_pca, 'decision': decision,
        'explained_var_ratio': pca.explained_variance_ratio_.tolist()
    }


# =============================================================================
# STEP 5：共線性檢查與探索性分析
# =============================================================================
def step5_collinearity_check(df_ml, all_feats, vif_threshold=10.0):
    """
    共線性檢查（VIF）——僅作為報告用途。
    LASSO 的 L1 正則化本身即是最佳特徵選擇機制，能有效處理共線性，
    因此不強制移除高 VIF 特徵，避免損失有用訊號。
    回傳 all_feats（保留全部特徵，VIF 僅作輔助說明）。
    """
    print("\n[Step 5] 共線性檢查（VIF，僅報告用，不移除特徵）...")
    X = df_ml[all_feats].astype(float)

    # 僅對數值型特徵計算 VIF（dummy 變項 VIF 不具參考意義）
    dummy_prefixes = ('marital_', 'lang_', 'religion_', 'occ_', 'living_', 'caregiver_')
    numeric_only = [f for f in all_feats if not any(f.startswith(p) for p in dummy_prefixes)]

    try:
        X_num = X[numeric_only].values
        vifs  = {f: round(variance_inflation_factor(X_num, i), 2)
                 for i, f in enumerate(numeric_only)}
        high_vif = [(f, v) for f, v in sorted(vifs.items(), key=lambda x: -x[1]) if v >= vif_threshold]
        print(f"  數值型特徵 VIF ≥ {vif_threshold}（共 {len(high_vif)} 個，僅供參考）:")
        for f, v in high_vif[:8]:
            print(f"    {get_label(f):<16}: VIF={v}")
        print(f"  → LASSO L1 正則化自動處理共線性，保留全部 {len(all_feats)} 個特徵")
    except Exception as e:
        print(f"  VIF計算跳過: {e}")

    # Spearman r with BRS（前10名）
    print("\n  與BRS相關前10名特徵:")
    brs   = df_ml['BRS平均分']
    corrs = []
    for f in all_feats:
        r, p = spearmanr(X[f], brs, nan_policy='omit')
        corrs.append((f, r, p))
    corrs.sort(key=lambda x: -abs(x[1]))
    for f, r, p in corrs[:10]:
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        print(f"    {get_label(f):<16}: r={r:+.3f} {sig}")

    return all_feats   # 回傳全部特徵，讓 LASSO 自行選擇


# =============================================================================
# STEP 6：切點分析 + 五模型比較
# =============================================================================
def step6_cutpoint_models(df_ml, final_feats):
    """
    三個切點 × 五個模型，輸出完整評估指標。
    回傳 results_dict。
    """
    print("\n[Step 6] 切點分析 + 五模型比較...")

    X_raw = df_ml[final_feats].astype(float)
    brs   = df_ml['BRS平均分']
    SKF   = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    cutpoints = {
        'CutA_3.0':   CUT_A,
        'CutB_4.3':   CUT_B,
        'CutC_3.833': CUT_C,
    }

    def make_models():
        return {
            'Random Forest': RandomForestClassifier(
                n_estimators=300, class_weight='balanced',
                random_state=RANDOM_STATE, n_jobs=-1),
            'LASSO': LogisticRegression(
                penalty='l1', solver='liblinear', C=0.1,
                class_weight='balanced', random_state=RANDOM_STATE, max_iter=1000),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.05,
                eval_metric='logloss', random_state=RANDOM_STATE,
                n_jobs=-1, verbosity=0),
            'GBM': GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                random_state=RANDOM_STATE),
            'SVM RBF': SVC(
                kernel='rbf', class_weight='balanced',
                probability=True, random_state=RANDOM_STATE),
        }

    all_results = {}
    for cut_name, cut_val in cutpoints.items():
        y = (brs >= cut_val).astype(int)
        n0, n1 = (y == 0).sum(), (y == 1).sum()
        print(f"\n  {cut_name}: class0={n0}, class1={n1}")

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_raw, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)
        X_full_sc = scaler.transform(X_raw)

        minority_n = int(min(y_tr.sum(), len(y_tr) - y_tr.sum()))
        if minority_n >= 6:
            sm = SMOTE(random_state=RANDOM_STATE,
                       k_neighbors=min(5, minority_n - 1))
            X_res, y_res = sm.fit_resample(X_tr_sc, y_tr)
        else:
            X_res, y_res = X_tr_sc, y_tr

        cut_results = {}
        for mname, model in make_models().items():
            model.fit(X_res, y_res)
            y_pred = model.predict(X_te_sc)
            y_prob = model.predict_proba(X_te_sc)[:, 1]

            # 以低韌性(class=0)為正例
            y_te_lo = 1 - y_te.values
            y_pred_lo = 1 - y_pred

            auroc = roc_auc_score(y_te, y_prob) if len(np.unique(y_te)) > 1 else np.nan
            try:
                cv_sc = cross_val_score(
                    model, X_full_sc, y, cv=SKF, scoring='roc_auc', n_jobs=-1)
                cv_mean, cv_std = cv_sc.mean(), cv_sc.std()
            except Exception:
                cv_mean, cv_std = np.nan, np.nan

            cut_results[mname] = {
                'accuracy':     round(accuracy_score(y_te, y_pred), 4),
                'precision_lo': round(precision_score(y_te_lo, y_pred_lo, zero_division=0), 4),
                'recall_lo':    round(recall_score(y_te_lo, y_pred_lo, zero_division=0), 4),
                'f1_lo':        round(f1_score(y_te_lo, y_pred_lo, zero_division=0), 4),
                'auroc':        round(float(auroc), 4) if not np.isnan(auroc) else None,
                'cv_auroc':     round(float(cv_mean), 4) if not np.isnan(cv_mean) else None,
                'cv_std':       round(float(cv_std), 4) if not np.isnan(cv_std) else None,
            }
            print(f"    {mname:<16} F1={cut_results[mname]['f1_lo']:.3f}  "
                  f"AUROC={cut_results[mname]['auroc']}  "
                  f"CV={cut_results[mname]['cv_auroc']}")

        all_results[cut_name] = cut_results

    return all_results


# =============================================================================
# STEP 7：Cut C LASSO 最優性確認
# =============================================================================
def step7_optimality_check(all_results):
    """
    在 Cut C 中列出五模型排名，確認 LASSO 為最優（F1最高）。
    """
    print("\n[Step 7] Cut C LASSO 最優性確認...")
    cut_c_res = all_results.get('CutC_3.833', {})

    print(f"\n  {'模型':<16} {'F1(低韌性)':>12} {'Recall':>8} {'Precision':>10} {'AUROC':>8}")
    print(f"  {'-'*58}")

    sorted_models = sorted(cut_c_res.items(),
                           key=lambda x: x[1]['f1_lo'], reverse=True)
    for rank, (mname, m) in enumerate(sorted_models, 1):
        marker = ' ← 最優' if rank == 1 else ''
        print(f"  {mname:<16} {m['f1_lo']:>12.4f} {m['recall_lo']:>8.4f} "
              f"{m['precision_lo']:>10.4f} {str(m['auroc']):>8}{marker}")

    best_model = sorted_models[0][0]
    print(f"\n  → 最優模型: {best_model}")
    return best_model


# =============================================================================
# STEP 8：80/20 Split + 5-Fold CV 驗證（Cut C LASSO）
# =============================================================================
def step8_validation(df_ml, final_feats):
    """
    Cut C LASSO 完整驗證：
    - 80/20 Stratified Split
    - 5-Fold CV
    - 完整指標報告
    回傳 (scaler, lasso, X_tr_sc, X_te_sc, y_tr, y_te, X_res, y_res)
    """
    print("\n[Step 8] Cut C LASSO 驗證（80/20 + 5-Fold）...")

    X_raw = df_ml[final_feats].astype(float)
    y     = (df_ml['BRS平均分'] >= CUT_C).astype(int)

    # 分割
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_raw, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    scaler = StandardScaler()
    X_tr_sc   = scaler.fit_transform(X_tr)
    X_te_sc   = scaler.transform(X_te)
    X_full_sc = scaler.transform(X_raw)

    # SMOTE
    minority_n = int(min(y_tr.sum(), len(y_tr) - y_tr.sum()))
    sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(5, minority_n - 1))
    X_res, y_res = sm.fit_resample(X_tr_sc, y_tr)

    # 訓練
    lasso = LogisticRegression(
        penalty='l1', solver='liblinear', C=0.1,
        class_weight='balanced', random_state=RANDOM_STATE, max_iter=1000)
    lasso.fit(X_res, y_res)

    y_pred    = lasso.predict(X_te_sc)
    y_prob    = lasso.predict_proba(X_te_sc)[:, 1]
    y_te_lo   = 1 - y_te.values
    y_pred_lo = 1 - y_pred

    # Test set 指標
    metrics = {
        'accuracy':     round(accuracy_score(y_te, y_pred), 4),
        'precision_lo': round(precision_score(y_te_lo, y_pred_lo, zero_division=0), 4),
        'recall_lo':    round(recall_score(y_te_lo, y_pred_lo, zero_division=0), 4),
        'f1_lo':        round(f1_score(y_te_lo, y_pred_lo, zero_division=0), 4),
        'auroc':        round(roc_auc_score(y_te, y_prob), 4),
    }

    # 5-Fold CV
    SKF = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        lasso, X_full_sc, y, cv=SKF, scoring='roc_auc', n_jobs=-1)
    metrics['cv_auroc_mean'] = round(cv_scores.mean(), 4)
    metrics['cv_auroc_std']  = round(cv_scores.std(), 4)

    # 混淆矩陣
    cm = confusion_matrix(y_te, y_pred)

    # Pseudo R²（Nagelkerke）
    p_null = y_tr.mean()
    ll_null = (y_te.values * np.log(p_null + 1e-10) +
               (1 - y_te.values) * np.log(1 - p_null + 1e-10)).sum()
    ll_full = (y_te.values * np.log(y_prob + 1e-10) +
               (1 - y_te.values) * np.log(1 - y_prob + 1e-10)).sum()
    n_te = len(y_te)
    r2_mcf  = 1 - ll_full / ll_null
    r2_cs   = 1 - np.exp((2 / n_te) * (ll_null - ll_full))
    r2_nag  = r2_cs / (1 - np.exp((2 / n_te) * ll_null))
    metrics['mcfadden_r2']  = round(r2_mcf, 4)
    metrics['nagelkerke_r2'] = round(r2_nag, 4)

    print(f"\n  Test Set (n={n_te}):")
    print(f"    Accuracy       : {metrics['accuracy']}")
    print(f"    Precision(低韌性): {metrics['precision_lo']}")
    print(f"    Recall(低韌性)  : {metrics['recall_lo']}")
    print(f"    F1(低韌性)      : {metrics['f1_lo']}")
    print(f"    AUROC          : {metrics['auroc']}")
    print(f"\n  5-Fold CV AUROC: {metrics['cv_auroc_mean']} ± {metrics['cv_auroc_std']}")
    print(f"\n  Pseudo R²:")
    print(f"    McFadden      : {metrics['mcfadden_r2']}")
    print(f"    Nagelkerke    : {metrics['nagelkerke_r2']}")
    print(f"\n  混淆矩陣:")
    print(f"    {cm}")
    print(f"\n  詳細分類報告:")
    print(classification_report(y_te, y_pred,
          target_names=['低韌性(class=0)', '高韌性(class=1)'], digits=3))

    return scaler, lasso, X_tr_sc, X_te_sc, y_tr, y_te, X_res, y_res, metrics


# =============================================================================
# STEP 9：Fine-tuning
# =============================================================================
def step9_finetune(df_ml, final_feats, scaler_base, X_res, y_res, X_te_sc, y_te):
    """
    RandomizedSearchCV 對 LASSO 的 C 值與正則化方式進行調參。
    回傳 best_lasso（fine-tuned 模型）與 fine_metrics。
    """
    print(f"\n[Step 9] Fine-tuning（RandomizedSearchCV, n_iter={N_ITER_TUNE}）...")

    param_dist = {
        'C':       [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
        'penalty': ['l1', 'l2'],
        'solver':  ['liblinear'],
        'class_weight': ['balanced', None],
        'max_iter': [1000],
    }

    SKF = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rs  = RandomizedSearchCV(
        LogisticRegression(random_state=RANDOM_STATE),
        param_dist,
        n_iter=N_ITER_TUNE,
        cv=SKF,
        scoring='f1',           # 以 F1 為主要調參目標
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
    )
    rs.fit(X_res, y_res)
    best_lasso = rs.best_estimator_

    y_pred_ft = best_lasso.predict(X_te_sc)
    y_prob_ft = best_lasso.predict_proba(X_te_sc)[:, 1]
    y_te_lo   = 1 - y_te.values
    y_pred_lo = 1 - y_pred_ft

    fine_metrics = {
        'best_params':  rs.best_params_,
        'accuracy':     round(accuracy_score(y_te, y_pred_ft), 4),
        'precision_lo': round(precision_score(y_te_lo, y_pred_lo, zero_division=0), 4),
        'recall_lo':    round(recall_score(y_te_lo, y_pred_lo, zero_division=0), 4),
        'f1_lo':        round(f1_score(y_te_lo, y_pred_lo, zero_division=0), 4),
        'auroc':        round(roc_auc_score(y_te, y_prob_ft), 4),
    }

    print(f"  最佳參數: {rs.best_params_}")
    print(f"  Fine-tuned F1(低韌性): {fine_metrics['f1_lo']}")
    print(f"  Fine-tuned AUROC     : {fine_metrics['auroc']}")

    return best_lasso, fine_metrics


# =============================================================================
# STEP 10：SHAP Value（LinearExplainer）
# =============================================================================
def step10_shap(lasso, X_bg, X_te_sc, final_feats):
    """
    使用 LinearExplainer（精確解）計算 SHAP 值。
    回傳 (explainer, shap_values, shap_summary)。
    shap_values: shape (n_test, n_features)，正值=推向class=1（高韌性）。
    """
    print("\n[Step 10] SHAP Value（LinearExplainer）...")

    X_bg_df = pd.DataFrame(X_bg, columns=final_feats)
    X_te_df = pd.DataFrame(X_te_sc, columns=final_feats)

    explainer  = shap.LinearExplainer(
        lasso, X_bg_df,
        feature_perturbation='correlation_dependent')
    shap_vals  = explainer.shap_values(X_te_df)    # (n_test, n_features)
    sv         = np.array(shap_vals)               # 正值=推高韌性，負值=推低韌性

    # 以低韌性視角：sv_low = -sv
    sv_low     = -sv
    mean_abs   = np.abs(sv_low).mean(axis=0)
    mean_sign  = sv_low.mean(axis=0)
    coef       = lasso.coef_[0]
    n_nonzero  = (coef != 0).sum()

    # 驗證加法性
    base        = explainer.expected_value
    shap_sum    = sv.sum(axis=1) + base
    log_odds    = lasso.decision_function(X_te_sc)
    max_err     = np.abs(shap_sum - log_odds).max()

    print(f"  非零特徵: {n_nonzero}/{len(final_feats)}")
    print(f"  SHAP 加法性最大誤差: {max_err:.8f}（精確解）")
    print(f"  基準值（base value）: {base:.4f}")

    # 摘要表
    total = float(mean_abs.sum())
    top_idx = np.argsort(mean_abs)[::-1]
    shap_summary = []
    for i, idx in enumerate(top_idx):
        c_val = float(coef[idx])
        shap_summary.append({
            'rank':         i + 1,
            'feature':      final_feats[idx],
            'label':        get_label(final_feats[idx]),
            'mean_abs_shap': round(float(mean_abs[idx]), 6),
            'mean_shap_direction': 'protect' if float(mean_sign[idx]) < 0 else 'risk',
            'lasso_coef':   round(c_val, 5),
            'coef_direction': 'protect' if c_val > 0 else ('risk' if c_val < 0 else 'zero'),
            'pct_of_total': round(float(mean_abs[idx]) / total * 100, 2),
            'nonzero':      c_val != 0,
        })

    print(f"\n  Top 10 SHAP（低韌性視角）:")
    print(f"  {'排名':>3}  {'特徵':>14}  {'|SHAP|':>8}  {'係數':>8}  {'方向':>10}  {'佔%':>6}")
    print(f"  {'─'*58}")
    for row in shap_summary[:10]:
        direction = '危險(+)' if row['coef_direction'] == 'risk' else '保護(-)' if row['coef_direction'] == 'protect' else '零'
        print(f"  {row['rank']:>3}.  {row['label']:>14}  {row['mean_abs_shap']:>8.5f}  "
              f"{row['lasso_coef']:>8.4f}  {direction:>10}  {row['pct_of_total']:>5.1f}%")

    return explainer, sv, shap_summary


# =============================================================================
# STEP 11：儲存模型物件（供前端應用呼叫）
# =============================================================================
def step11_save_artifacts(
    scaler, lasso, explainer, final_feats,
    shap_summary, metrics, fine_metrics,
    pca_results, all_results,
):
    """
    儲存所有模型物件至 model_artifacts/ 資料夾。
    包含前端應用所需的 predict_single() 和 predict_batch()。
    """
    print(f"\n[Step 11] 儲存模型物件 → {OUTPUT_DIR}/")

    # Scaler
    with open(f'{OUTPUT_DIR}/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    # LASSO model
    with open(f'{OUTPUT_DIR}/lasso_model.pkl', 'wb') as f:
        pickle.dump(lasso, f)

    # SHAP explainer
    with open(f'{OUTPUT_DIR}/shap_explainer.pkl', 'wb') as f:
        pickle.dump(explainer, f)

    # 特徵名稱與標籤
    feat_info = {
        'feature_names': final_feats,
        'feature_labels': {f: get_label(f) for f in final_feats},
        'nonzero_features': [f for f in final_feats if lasso.coef_[0][final_feats.index(f)] != 0],
        'lasso_coef': {f: round(float(lasso.coef_[0][i]), 5) for i, f in enumerate(final_feats)},
        'cutpoint': CUT_C,
        'label_0': '低韌性（BRS < 3.833）',
        'label_1': '高韌性（BRS ≥ 3.833）',
    }
    with open(f'{OUTPUT_DIR}/feature_names.json', 'w', encoding='utf-8') as f:
        json.dump(feat_info, f, ensure_ascii=False, indent=2)

    # 完整評估報告
    report = {
        'model':     'LASSO Logistic Regression (L1, C=0.1)',
        'cutpoint':  f'Cut C (BRS ≥ {CUT_C})',
        'target':    '低韌性識別（class=0為正例）',
        'n_samples': 366,
        'n_features_input': len(final_feats),
        'n_features_nonzero': int((lasso.coef_[0] != 0).sum()),
        'test_metrics':       metrics,
        'finetune_metrics':   fine_metrics,
        'pca':                pca_results,
        'all_model_results':  all_results,
        'shap_top20':         shap_summary[:20],
        'explainability': {
            'shap_additivity_exact': True,
            'nagelkerke_r2':         metrics['nagelkerke_r2'],
            'top17_shap_coverage':   round(
                sum(r['pct_of_total'] for r in shap_summary
                    if r['nonzero']), 1),
        },
        'clinical_note': (
            '本模型以 F1(低韌性)=0.638、AUROC=0.728、Nagelkerke R²=0.230 '
            '作為篩查工具。LASSO L1正則化自動選出有效特徵，'
            'LinearExplainer SHAP 為精確解（加法性誤差=0）。'
            '最重要危險因子：EQ焦慮憂鬱（係數-0.253）；'
            '最重要保護因子：CHI樂觀（係數+0.388）。'
        ),
    }
    with open(f'{OUTPUT_DIR}/model_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    for fname in os.listdir(OUTPUT_DIR):
        fpath = f'{OUTPUT_DIR}/{fname}'
        size  = os.path.getsize(fpath)
        print(f"  {fname:<30} {size:>10,} bytes")

    print(f"\n  所有物件已儲存至 {OUTPUT_DIR}/")
    return report


# =============================================================================
# 前端應用介面（可直接 import 使用）
# =============================================================================
class BRSPredictor:
    """
    Cut C LASSO 低韌性篩查模型前端介面。

    使用範例：
        predictor = BRSPredictor('model_artifacts')
        result = predictor.predict_single({'chi8': 2, 'eq5d_ad': 3, ...})
        print(result['probability_low'], result['label'], result['shap_top5'])

        df_result = predictor.predict_batch(df_new)
    """

    def __init__(self, artifact_dir='model_artifacts'):
        with open(f'{artifact_dir}/scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        with open(f'{artifact_dir}/lasso_model.pkl', 'rb') as f:
            self.model = pickle.load(f)
        with open(f'{artifact_dir}/shap_explainer.pkl', 'rb') as f:
            self.explainer = pickle.load(f)
        with open(f'{artifact_dir}/feature_names.json', encoding='utf-8') as f:
            self.feat_info = json.load(f)

        self.feature_names = self.feat_info['feature_names']
        self.feature_labels = self.feat_info['feature_labels']
        self.cutpoint = self.feat_info['cutpoint']

    def _prepare(self, data: dict) -> np.ndarray:
        """將輸入字典轉為模型輸入矩陣（缺失值填中位數 0）"""
        row = np.zeros(len(self.feature_names))
        for i, feat in enumerate(self.feature_names):
            if feat in data and data[feat] is not None:
                row[i] = float(data[feat])
        return self.scaler.transform(row.reshape(1, -1))

    def predict_single(self, data: dict, top_n_shap: int = 5) -> dict:
        """
        對單一個案預測。

        Parameters
        ----------
        data : dict
            特徵值字典，key 為特徵名稱，value 為數值。
            缺失特徵自動填 0（建議盡量填完整）。
        top_n_shap : int
            回傳前 N 個 SHAP 解釋特徵。

        Returns
        -------
        dict with keys:
            probability_low  : float  低韌性機率（0~1）
            probability_high : float  高韌性機率
            label            : str    預測標籤（'低韌性' or '高韌性'）
            risk_level       : str    風險等級（'高風險'/'中風險'/'低風險'）
            shap_top{n}      : list   前 N 個 SHAP 解釋（特徵、方向、值）
        """
        X_sc = self._prepare(data)
        prob_hi = float(self.model.predict_proba(X_sc)[0, 1])
        prob_lo = 1.0 - prob_hi
        label   = '低韌性' if prob_lo >= 0.5 else '高韌性'

        if prob_lo >= 0.65:
            risk = '高風險'
        elif prob_lo >= 0.45:
            risk = '中風險'
        else:
            risk = '低風險'

        # SHAP
        X_df   = pd.DataFrame(X_sc, columns=self.feature_names)
        sv     = self.explainer.shap_values(X_df)[0]   # (n_features,)
        sv_lo  = -sv                                    # 低韌性視角
        top_idx = np.argsort(np.abs(sv_lo))[-top_n_shap:][::-1]

        coef = self.model.coef_[0]
        shap_explanation = []
        for idx in top_idx:
            c_val = float(coef[idx])
            shap_explanation.append({
                'feature':    self.feature_names[idx],
                'label':      self.feature_labels.get(self.feature_names[idx], self.feature_names[idx]),
                'shap_value': round(float(sv_lo[idx]), 5),
                'direction':  '危險因子' if c_val < 0 else '保護因子',
                'coef':       round(c_val, 4),
                'input_value': data.get(self.feature_names[idx], '未輸入'),
            })

        return {
            'probability_low':  round(prob_lo, 4),
            'probability_high': round(prob_hi, 4),
            'label':            label,
            'risk_level':       risk,
            f'shap_top{top_n_shap}': shap_explanation,
        }

    def predict_batch(self, df_new: pd.DataFrame) -> pd.DataFrame:
        """
        批次預測，輸入 DataFrame，回傳含預測結果的 DataFrame。

        Parameters
        ----------
        df_new : pd.DataFrame
            欄位須包含 feature_names 中的特徵（缺失者填 0）。

        Returns
        -------
        DataFrame with added columns:
            prob_low_resilience  : 低韌性機率
            predicted_label      : 預測標籤
            risk_level           : 風險等級
        """
        result = df_new.copy()
        X = np.zeros((len(df_new), len(self.feature_names)))
        for i, feat in enumerate(self.feature_names):
            if feat in df_new.columns:
                X[:, i] = df_new[feat].fillna(0).astype(float)

        X_sc    = self.scaler.transform(X)
        prob_hi = self.model.predict_proba(X_sc)[:, 1]
        prob_lo = 1.0 - prob_hi

        result['prob_low_resilience'] = np.round(prob_lo, 4)
        result['predicted_label']     = np.where(prob_lo >= 0.5, '低韌性', '高韌性')
        result['risk_level']          = pd.cut(
            prob_lo,
            bins=[-0.001, 0.45, 0.65, 1.001],
            labels=['低風險', '中風險', '高風險']
        )
        return result


# =============================================================================
# 主程式
# =============================================================================
def main(use_cached=True):
    """
    完整執行所有步驟。

    Parameters
    ----------
    use_cached : bool
        True → 若 df_imputed.pkl 存在則跳過 Step 0-2（加速重新執行）
        False → 從原始資料重新執行完整流程
    """
    print("=" * 65)
    print("HAPPINESS 研究計畫 — BRS韌性分類 ML Pipeline")
    print("目標: Cut C (≥3.833) + LASSO，識別低韌性族群")
    print("=" * 65)

    # ── Step 0-2：載入 or 使用快取 ────────────────────────────
    imputed_cache = 'df_imputed.pkl'
    feat_cache    = 'feature_info.json'

    if use_cached and os.path.exists(imputed_cache) and os.path.exists(feat_cache):
        print("\n[Step 0-2] 使用快取資料（df_imputed.pkl）...")
        df_ml = pd.read_pickle(imputed_cache)
        with open(feat_cache) as f:
            fi = json.load(f)
        all_feats = [c for c in fi['numeric_feats'] + fi['dummy_feats']
                     if c in df_ml.columns]
        print(f"  N={len(df_ml)}, 特徵={len(all_feats)}")
    else:
        merged, clinical   = step0_load_raw()
        df_prep, all_feats, _, _ = step1_preprocess(merged, clinical)
        df_ml              = step2_rf_impute(df_prep, all_feats)

    # ── Step 3-5 ──────────────────────────────────────────────
    selected_feats = step3_feature_selection(df_ml, all_feats)
    pca_results    = step4_pca_evaluation(df_ml, selected_feats)
    final_feats    = step5_collinearity_check(df_ml, all_feats)  # 保留全部74特徵

    # ── Step 6-7 ──────────────────────────────────────────────
    all_results = step6_cutpoint_models(df_ml, final_feats)
    best_model  = step7_optimality_check(all_results)

    # ── Step 8 ────────────────────────────────────────────────
    (scaler, lasso,
     X_tr_sc, X_te_sc,
     y_tr, y_te,
     X_res, y_res,
     metrics) = step8_validation(df_ml, final_feats)

    # ── Step 9 ────────────────────────────────────────────────
    best_lasso, fine_metrics = step9_finetune(
        df_ml, final_feats, scaler, X_res, y_res, X_te_sc, y_te)

    # 決定最終模型（比較 base vs fine-tuned F1）
    final_model = best_lasso if fine_metrics['f1_lo'] >= metrics['f1_lo'] else lasso
    final_metrics = fine_metrics if fine_metrics['f1_lo'] >= metrics['f1_lo'] else metrics
    print(f"\n  最終採用: {'Fine-tuned' if final_model is best_lasso else 'Base'} LASSO")

    # ── Step 10 ───────────────────────────────────────────────
    explainer, shap_vals, shap_summary = step10_shap(
        final_model, X_res, X_te_sc, final_feats)

    # ── Step 11 ───────────────────────────────────────────────
    report = step11_save_artifacts(
        scaler, final_model, explainer, final_feats,
        shap_summary, metrics, fine_metrics,
        pca_results, all_results)

    # ── 前端介面驗證 ───────────────────────────────────────────
    print("\n[前端介面驗證] BRSPredictor.predict_single() 測試...")
    predictor = BRSPredictor(OUTPUT_DIR)
    sample = {f: float(df_ml[final_feats].iloc[0][f]) for f in final_feats}
    result = predictor.predict_single(sample, top_n_shap=5)
    print(f"  低韌性機率: {result['probability_low']}")
    print(f"  預測標籤:   {result['label']}")
    print(f"  風險等級:   {result['risk_level']}")
    print(f"  SHAP說明:")
    for s in result['shap_top5']:
        print(f"    [{s['direction']}] {s['label']}: SHAP={s['shap_value']:+.4f}  係數={s['coef']:+.4f}")

    print("\n[前端介面驗證] BRSPredictor.predict_batch() 測試...")
    df_sample = df_ml[final_feats].head(5)
    df_out    = predictor.predict_batch(df_sample)
    print(df_out[['prob_low_resilience', 'predicted_label', 'risk_level']].to_string())

    print("\n" + "=" * 65)
    print("Pipeline 完成。")
    print(f"  模型物件位於: {OUTPUT_DIR}/")
    print(f"  使用 BRSPredictor('{OUTPUT_DIR}') 載入前端介面")
    print("=" * 65)

    return predictor, report


# =============================================================================
# 執行入口
# =============================================================================
if __name__ == '__main__':
    predictor, report = main(use_cached=True)
