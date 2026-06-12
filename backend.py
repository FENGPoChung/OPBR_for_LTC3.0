"""
=======================================================================
韌性預測平台 — FastAPI 後端
=======================================================================
安裝需求（一次）：
  pip install fastapi uvicorn python-multipart pandas openpyxl
  pip install scikit-learn imbalanced-learn xgboost shap

啟動方式：
  uvicorn backend:app --reload --port 8000

API 端點：
  GET  /health              → 健康檢查
  POST /predict/single      → 單筆預測
  POST /predict/batch       → 批次上傳預測（Excel / CSV）
  GET  /sites               → 取得所有據點清單
  GET  /stats               → 全台統計摘要
  GET  /report              → SHAP 因素報告
=======================================================================
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional
import pickle, json, io, os
import numpy as np
import pandas as pd
import shap

# ─── 載入模型物件 ─────────────────────────────────────────────
ARTIFACT_DIR = os.environ.get('MODEL_DIR', '../model_artifacts')

def load_artifacts():
    with open(f'{ARTIFACT_DIR}/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open(f'{ARTIFACT_DIR}/lasso_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open(f'{ARTIFACT_DIR}/shap_explainer.pkl', 'rb') as f:
        explainer = pickle.load(f)
    with open(f'{ARTIFACT_DIR}/feature_names.json', encoding='utf-8') as f:
        feat_info = json.load(f)
    return scaler, model, explainer, feat_info

try:
    scaler, model, explainer, feat_info = load_artifacts()
    FEATURE_NAMES = feat_info['feature_names']
    FEATURE_LABELS = feat_info['feature_labels']
    LASSO_COEF = feat_info['lasso_coef']
    CUTPOINT = feat_info['cutpoint']
    print(f"[OK] 模型載入成功，特徵數={len(FEATURE_NAMES)}，切點={CUTPOINT}")
except Exception as e:
    print(f"[WARN] 模型載入失敗: {e}，使用 Demo 模式")
    scaler = model = explainer = None
    FEATURE_NAMES = []
    FEATURE_LABELS = {}
    LASSO_COEF = {}
    CUTPOINT = 3.833

# ─── 資料庫（SQLite，簡易）────────────────────────────────────
import sqlite3, datetime

DB_PATH = 'resilience.db'

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        case_id TEXT,
        site_name TEXT,
        village TEXT,
        county TEXT,
        prob_low REAL,
        label TEXT,
        risk_level TEXT,
        shap_json TEXT,
        created_at TEXT
    )''')
    conn.execute('''CREATE TABLE IF NOT EXISTS batches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id TEXT,
        site_name TEXT,
        filename TEXT,
        n_total INTEGER,
        n_low INTEGER,
        prevalence REAL,
        created_at TEXT
    )''')
    conn.commit()
    conn.close()

init_db()

# ─── FastAPI 應用 ──────────────────────────────────────────────
app = FastAPI(
    title='韌性預測平台 API',
    description='Cut C LASSO 低韌性篩查模型',
    version='1.0.0'
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],          # 正式環境請限制為你的前端網域
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

# ─── Helper：預測 ─────────────────────────────────────────────
def predict_rows(df_input: pd.DataFrame):
    """
    輸入 DataFrame（含特徵欄位），回傳加上預測結果的 DataFrame。
    未知欄位填 0，scaler 轉換後送進模型。
    """
    if model is None:
        # Demo 模式：用簡化公式模擬
        df_input['prob_low'] = np.random.uniform(0.2, 0.85, len(df_input))
    else:
        X = np.zeros((len(df_input), len(FEATURE_NAMES)))
        for i, feat in enumerate(FEATURE_NAMES):
            if feat in df_input.columns:
                X[:, i] = pd.to_numeric(df_input[feat], errors='coerce').fillna(0)
        X_sc = scaler.transform(X)
        prob_hi = model.predict_proba(X_sc)[:, 1]
        df_input['prob_low'] = 1 - prob_hi

    df_input['label'] = df_input['prob_low'].apply(
        lambda p: '低韌性' if p >= 0.5 else '高韌性')
    df_input['risk_level'] = df_input['prob_low'].apply(
        lambda p: '高風險' if p >= 0.65 else ('中風險' if p >= 0.45 else '低風險'))
    return df_input


def get_shap_for_row(row_dict: dict, top_n: int = 10):
    """計算單筆 SHAP 解釋，回傳前 top_n 特徵"""
    if explainer is None:
        return []
    x = np.zeros(len(FEATURE_NAMES))
    for i, feat in enumerate(FEATURE_NAMES):
        if feat in row_dict and row_dict[feat] is not None:
            try:
                x[i] = float(row_dict[feat])
            except (ValueError, TypeError):
                pass
    x_sc = scaler.transform(x.reshape(1, -1))
    x_df = pd.DataFrame(x_sc, columns=FEATURE_NAMES)
    sv = explainer.shap_values(x_df)[0]   # (n_features,) → class=1 log-odds
    sv_low = -sv                           # 低韌性視角
    top_idx = np.argsort(np.abs(sv_low))[-top_n:][::-1]
    result = []
    for idx in top_idx:
        feat = FEATURE_NAMES[idx]
        coef = LASSO_COEF.get(feat, 0)
        result.append({
            'feature':    feat,
            'label':      FEATURE_LABELS.get(feat, feat),
            'shap_value': round(float(sv_low[idx]), 5),
            'direction':  '危險因子' if coef < 0 else '保護因子',
            'coef':       round(coef, 5),
            'input_value': row_dict.get(feat),
        })
    return result


# ─── API Routes ───────────────────────────────────────────────

@app.get('/health')
def health():
    return {
        'status': 'ok',
        'model_loaded': model is not None,
        'cutpoint': CUTPOINT,
        'n_features': len(FEATURE_NAMES),
    }


class SingleInput(BaseModel):
    case_id: Optional[str] = None
    site_name: Optional[str] = None
    village: Optional[str] = None
    county: Optional[str] = None
    features: dict   # 特徵值 dict，key=特徵名稱，value=數值


@app.post('/predict/single')
def predict_single(payload: SingleInput):
    """單筆個案預測"""
    row = payload.features
    x = np.zeros(len(FEATURE_NAMES))
    for i, feat in enumerate(FEATURE_NAMES):
        if feat in row and row[feat] is not None:
            try:
                x[i] = float(row[feat])
            except (ValueError, TypeError):
                pass

    if model is None:
        prob_lo = float(np.random.uniform(0.3, 0.8))
    else:
        x_sc = scaler.transform(x.reshape(1, -1))
        prob_hi = float(model.predict_proba(x_sc)[0, 1])
        prob_lo = 1.0 - prob_hi

    label = '低韌性' if prob_lo >= 0.5 else '高韌性'
    risk  = '高風險' if prob_lo >= 0.65 else ('中風險' if prob_lo >= 0.45 else '低風險')
    shap_vals = get_shap_for_row(row, top_n=10)

    # 儲存到 DB
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        'INSERT INTO predictions (case_id,site_name,village,county,prob_low,label,risk_level,shap_json,created_at) VALUES (?,?,?,?,?,?,?,?,?)',
        (payload.case_id, payload.site_name, payload.village, payload.county,
         prob_lo, label, risk, json.dumps(shap_vals, ensure_ascii=False),
         datetime.datetime.now().isoformat())
    )
    conn.commit(); conn.close()

    return {
        'case_id':         payload.case_id,
        'site_name':       payload.site_name,
        'village':         payload.village,
        'probability_low': round(prob_lo, 4),
        'label':           label,
        'risk_level':      risk,
        'shap_top10':      shap_vals,
        'cutpoint':        CUTPOINT,
    }


@app.post('/predict/batch')
async def predict_batch(
    file: UploadFile = File(...),
    site_name: Optional[str] = None,
):
    """批次上傳（Excel / CSV）→ 回傳 JSON 預測結果"""
    content = await file.read()
    fname = file.filename.lower()
    try:
        if fname.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(content))
        elif fname.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(io.BytesIO(content))
        else:
            raise HTTPException(status_code=400, detail='僅支援 .xlsx .xls .csv')
    except Exception as e:
        raise HTTPException(status_code=422, detail=f'檔案讀取失敗: {e}')

    df = predict_rows(df)

    n_total = len(df)
    n_low   = int((df['label'] == '低韌性').sum())
    prev    = round(n_low / n_total * 100, 2) if n_total > 0 else 0

    # 儲存批次記錄
    batch_id = f"B{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        'INSERT INTO batches (batch_id,site_name,filename,n_total,n_low,prevalence,created_at) VALUES (?,?,?,?,?,?,?)',
        (batch_id, site_name or '', file.filename, n_total, n_low, prev,
         datetime.datetime.now().isoformat())
    )
    # 儲存個案預測
    for _, row in df.iterrows():
        conn.execute(
            'INSERT INTO predictions (case_id,site_name,village,county,prob_low,label,risk_level,shap_json,created_at) VALUES (?,?,?,?,?,?,?,?,?)',
            (str(row.get('個案編號', '')), site_name or str(row.get('site_name', '')),
             str(row.get('village', '')), str(row.get('county', '')),
             float(row['prob_low']), row['label'], row['risk_level'], '[]',
             datetime.datetime.now().isoformat())
        )
    conn.commit(); conn.close()

    results = df[['prob_low', 'label', 'risk_level']].copy()
    if '個案編號' in df.columns: results.insert(0, '個案編號', df['個案編號'])
    if 'village' in df.columns: results['village'] = df['village']
    if 'site_name' in df.columns: results['site_name'] = df['site_name']

    return {
        'batch_id':    batch_id,
        'n_total':     n_total,
        'n_low':       n_low,
        'prevalence':  prev,
        'site_name':   site_name,
        'results':     results.to_dict(orient='records'),
    }


@app.get('/predict/batch/export/{batch_id}')
def export_batch(batch_id: str):
    """下載特定批次的預測結果 Excel"""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        'SELECT case_id,site_name,village,county,prob_low,label,risk_level,created_at FROM predictions WHERE created_at >= (SELECT created_at FROM batches WHERE batch_id=?) ORDER BY prob_low DESC',
        (batch_id,)
    ).fetchall()
    conn.close()
    df = pd.DataFrame(rows, columns=['個案編號','據點','村里','縣市','低韌性機率','標籤','風險等級','評估時間'])
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    buf.seek(0)
    return StreamingResponse(buf, media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                             headers={'Content-Disposition': f'attachment; filename=batch_{batch_id}.xlsx'})


@app.get('/stats')
def get_stats():
    """全台統計摘要"""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        'SELECT site_name, COUNT(*) as total, SUM(CASE WHEN label="低韌性" THEN 1 ELSE 0 END) as low_n FROM predictions GROUP BY site_name ORDER BY low_n/CAST(total AS FLOAT) DESC'
    ).fetchall()
    conn.close()
    sites = [{'site': r[0], 'total': r[1], 'low_n': r[2],
              'prevalence': round(r[2]/r[1]*100, 1) if r[1] > 0 else 0} for r in rows]
    total = sum(s['total'] for s in sites)
    low_n = sum(s['low_n'] for s in sites)
    return {
        'total': total,
        'low_n': low_n,
        'prevalence': round(low_n/total*100, 1) if total > 0 else 0,
        'high_risk_sites': sum(1 for s in sites if s['prevalence'] > 40),
        'sites': sites,
    }


@app.get('/history')
def get_history():
    """批次歷史紀錄"""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        'SELECT batch_id,site_name,filename,n_total,n_low,prevalence,created_at FROM batches ORDER BY created_at DESC LIMIT 50'
    ).fetchall()
    conn.close()
    return [{'batch_id':r[0],'site':r[1],'filename':r[2],'n_total':r[3],'n_low':r[4],'prevalence':r[5],'date':r[6]} for r in rows]


@app.get('/report')
def get_report():
    """SHAP 因素報告（從 model_report.json 讀取）"""
    try:
        with open(f'{ARTIFACT_DIR}/model_report.json', encoding='utf-8') as f:
            report = json.load(f)
        return report
    except FileNotFoundError:
        return {'error': 'model_report.json 不存在'}


@app.get('/sites/ccare')
def get_ccare_sites():
    """
    社區照顧關懷據點清單。
    
    正式使用說明：
    1. 從 ccare.sfaa.gov.tw 下載最新據點清單 Excel
    2. 放在本目錄，命名為 ccare_sites.xlsx
    3. 欄位：據點名稱、縣市、鄉鎮市區、村里、地址、電話、經度、緯度
    
    若檔案不存在，回傳說明訊息。
    """
    sites_file = 'ccare_sites.xlsx'
    if os.path.exists(sites_file):
        df = pd.read_excel(sites_file)
        return {'source': 'ccare_sites.xlsx', 'count': len(df), 'sites': df.to_dict(orient='records')}
    else:
        return {
            'source': 'demo',
            'message': '請下載 ccare.sfaa.gov.tw 的據點清單並命名為 ccare_sites.xlsx',
            'download_url': 'https://ccare.sfaa.gov.tw/home/other/download',
            'count': 0,
            'sites': []
        }


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('backend:app', host='0.0.0.0', port=8000, reload=True)
