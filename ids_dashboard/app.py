# app.py
import os
import io
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, jsonify, flash, send_file

UPLOAD_DIR = "uploads"
DATA_DIR = "data"
MASTER_CSV = os.path.join(DATA_DIR, "master.csv")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "replace-with-secure-key"

# ---------- Helpers ----------
def safe_read_csv(path):
    """尝试读取 CSV，处理常见编码/分隔符问题。"""
    try:
        return pd.read_csv(path)
    except Exception:
        # 尝试以 utf-8-sig / latin1 / 自动分隔 sniff 等策略
        try:
            return pd.read_csv(path, encoding='utf-8-sig')
        except Exception:
            return pd.read_csv(path, encoding='latin1')

def load_master():
    if os.path.exists(MASTER_CSV):
        return safe_read_csv(MASTER_CSV)
    else:
        return None

def save_master(df):
    df.to_csv(MASTER_CSV, index=False)

def merge_and_save(new_df):
    """将 new_df 与 master.csv 合并并保存，自动去重（优先按 id 列去重）"""
    master = load_master()
    if master is None:
        combined = new_df.copy()
    else:
        combined = pd.concat([master, new_df], ignore_index=True)
    # 自动去重：如果存在 'id' 列则以此为主键，否则去重所有列
    if 'id' in combined.columns:
        combined = combined.drop_duplicates(subset=['id'])
    else:
        combined = combined.drop_duplicates()
    save_master(combined)
    return combined

# ---------- Column detection utilities ----------
COMMON_ATTACK_COLS = ['attack_cat', 'attack', 'label', 'attack_type']
COMMON_PROTO_COLS = ['proto', 'protocol', 'Protocol']
COMMON_DURATION_COLS = ['dur', 'duration', 'conn_dur', 'connection_duration', 'time_duration']

def detect_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    # try lowercase matching
    lower_map = {col.lower():col for col in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None

def compute_duration_series(df):
    """返回一个数值 Series 表示连接时长（秒或原始单位通用）。
       尝试找到 duration 列，或根据时间戳列推算（例如 start/end）。
       返回 None 表示无法计算。
    """
    # 1) 直接常见列
    dur_col = detect_column(df, COMMON_DURATION_COLS)
    if dur_col:
        # 转为数值，忽略异常
        return pd.to_numeric(df[dur_col], errors='coerce')
    # 2) 尝试基于时间列推导（常见 start/end 字段名）
    time_cols = [c for c in df.columns if 'time' in c.lower() or 'start' in c.lower() or 'end' in c.lower()]
    # try pairs like start_time and end_time, or stime/etime
    candidates = [('st', 'et'), ('start', 'end'), ('stime','etime'), ('start_time','end_time')]
    for a,b in candidates:
        if a in df.columns and b in df.columns:
            try:
                s = pd.to_datetime(df[a], errors='coerce')
                e = pd.to_datetime(df[b], errors='coerce')
                return (e - s).dt.total_seconds()
            except Exception:
                continue
    # fallback: if there are exactly two timestamp-like columns, try them
    datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) or 'time' in c.lower()]
    if len(datetime_cols) >= 2:
        try:
            s = pd.to_datetime(df[datetime_cols[0]], errors='coerce')
            e = pd.to_datetime(df[datetime_cols[1]], errors='coerce')
            return (e - s).dt.total_seconds()
        except Exception:
            pass
    return None

# ---------- Routes ----------
@app.route('/')
def index():
    master_exists = os.path.exists(MASTER_CSV)
    return render_template('index.html', master_exists=master_exists)

@app.route('/upload', methods=['POST'])
def upload():
    """
    接收上传的 CSV 文件并合并到 master.csv（追加并去重）。
    表单字段名: file
    """
    if 'file' not in request.files:
        flash("No file part")
        return redirect(url_for('index'))
    f = request.files['file']
    if f.filename == '':
        flash("No selected file")
        return redirect(url_for('index'))
    # 保存临时
    save_path = os.path.join(UPLOAD_DIR, f.filename)
    f.save(save_path)
    # 读取并合并
    try:
        df_new = safe_read_csv(save_path)
    except Exception as e:
        flash(f"Failed to read CSV: {e}")
        return redirect(url_for('index'))
    merged = merge_and_save(df_new)
    n_total = len(merged)
    flash(f"Uploaded {f.filename} — merged. Master now has {n_total} rows.")
    return redirect(url_for('index'))

@app.route('/api/preview', methods=['GET'])
def api_preview():
    """返回 master.csv 前 N 行用于预览"""
    master = load_master()
    if master is None:
        return jsonify({"ok": False, "msg": "no master dataset"}), 404
    n = int(request.args.get('n', 10))
    preview = master.head(n).to_dict(orient='records')
    return jsonify({"ok": True, "preview": preview, "n_rows": len(master)})

@app.route('/api/attack_counts')
def api_attack_counts():
    master = load_master()
    if master is None:
        return jsonify([])
    col = detect_column(master, COMMON_ATTACK_COLS)
    if col is None:
        # 如果标记是 label (0/1)，我们把 0->benign, 1->attack
        if 'label' in master.columns:
            ser = master['label'].map({0: 'benign', 1: 'attack'}).fillna('unknown')
        else:
            # fallback: return empty
            return jsonify([])
    else:
        ser = master[col].fillna('benign')
    counts = ser.value_counts().to_dict()
    result = [{"name":k, "value":int(v)} for k,v in counts.items()]
    return jsonify(result)

@app.route('/api/proto_counts')
def api_proto_counts():
    master = load_master()
    if master is None:
        return jsonify([])
    col = detect_column(master, COMMON_PROTO_COLS)
    if col is None:
        return jsonify([])
    ser = master[col].fillna('UNKNOWN')
    counts = ser.value_counts().head(50).to_dict()   # top50
    result = [{"name":k, "value":int(v)} for k,v in counts.items()]
    return jsonify(result)

@app.route('/api/duration_hist')
def api_duration_hist():
    """返回 duration 的 histogram (counts + bin edges)"""
    master = load_master()
    if master is None:
        return jsonify({"bins":[], "counts":[]})
    dur_ser = compute_duration_series(master)
    if dur_ser is None:
        return jsonify({"bins":[], "counts":[]})
    # 清理 NaN 与极端值
    dur_ser = dur_ser.dropna()
    # optional: clip to some percentile to avoid极端值影响直方图
    low, high = np.percentile(dur_ser, [1, 99])
    clipped = dur_ser.clip(lower=low, upper=high)
    counts, bins = np.histogram(clipped, bins=40)   # 40 bins 默认
    return jsonify({
        "bins": bins.tolist(),    # len = nbins+1
        "counts": counts.tolist(),
        "unit": "seconds (approx)"
    })

@app.route('/api/summary')
def api_summary():
    """返回一些快速统计：rows, cols, null_counts_top"""
    master = load_master()
    if master is None:
        return jsonify({"ok": False, "msg": "no master dataset"})
    n_rows, n_cols = master.shape
    nulls = master.isnull().sum().sort_values(ascending=False).head(10).to_dict()
    dtypes = {c: str(dtype) for c,dtype in master.dtypes.items()}
    return jsonify({
        "ok": True,
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "top_nulls": nulls,
        "dtypes": dtypes
    })

@app.route('/download_master')
def download_master():
    if not os.path.exists(MASTER_CSV):
        flash("No master dataset yet")
        return redirect(url_for('index'))
    return send_file(MASTER_CSV, as_attachment=True)

# ---------- Run ----------
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
