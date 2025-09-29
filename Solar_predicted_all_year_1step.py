import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
import os

CSV_PATH   = 'power_solar.csv'
DATE_COL   = 'date'
TIME_COL   = 'time'
TARGET_COL = 'Power'

TEST_RATIO = 0.2                # 80/20 train/test
LR = 1e-3
EPOCHS = 100
BATCH_SIZE = 64
SEED = 42

# ========== 1) อ่านไฟล์ ==========
# หมายเหตุ: ถ้าไฟล์ใช้ทศนิยมเป็นจุลภาค เช่น 123,45 ให้เพิ่ม decimal=',' ใน read_csv
df = pd.read_csv(CSV_PATH, low_memory=False)

# ========== 2) รวมวันที่+เวลาเป็น timestamp ==========
df['timestamp'] = pd.to_datetime(
    df[DATE_COL].astype(str) + ' ' + df[TIME_COL].astype(str),
    errors='coerce',
    # dayfirst=True  # ถ้าวันที่เป็นรูปแบบ dd/mm/yyyy ให้เอาบรรทัดนี้ออกจากคอมเมนต์
)

# เก็บ "ค่าเดิมจากไฟล์" ไว้สำหรับ export ทีหลัง
raw_map = (df
           .dropna(subset=['timestamp', TARGET_COL])
           .assign(**{TARGET_COL: pd.to_numeric(df[TARGET_COL], errors='coerce')})
           .dropna(subset=[TARGET_COL])
           .sort_values('timestamp')
           .drop_duplicates(subset=['timestamp'], keep='last')   # ถ้าเวลาเดิมมีซ้ำ จะเก็บแถวสุดท้าย
           .set_index('timestamp')[[TARGET_COL]]
          )

# ทำความสะอาดหลักสำหรับโมเดล
df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors='coerce')
df = (df.dropna(subset=['timestamp', TARGET_COL])
        .sort_values('timestamp')
        .reset_index(drop=True))

# ========== 3) จัดกริดเวลา: ล็อกให้อยู่ที่ "นาที 30" (ถ้าเป็นกรณีส่วนใหญ่) และคงค่าเดิม ==========
tmp = df.set_index('timestamp')[[TARGET_COL]].sort_index()
tmp = tmp[~tmp.index.duplicated(keep='last')]  # กันเวลา duplicate

# เลือกนาทีที่พบมากสุด (คาดว่า 30)
minute_counts = tmp.index.minute.value_counts()
dominant_minute = int(minute_counts.idxmax())
if dominant_minute == 30 and (minute_counts[30] / minute_counts.sum()) >= 0.6:
    tmp = tmp[tmp.index.minute == 30]
    print("🔧 กรองให้เหลือเฉพาะเวลา :30 (ตัด :00 ออก)")

# คำนวณก้าวเวลา (นาที) จากข้อมูลจริง
diffs_min = (tmp.index.to_series().diff().dropna().dt.total_seconds() / 60).to_numpy()
step_min = int(np.round(np.median(diffs_min))) if len(diffs_min) else 60
if step_min <= 0:
    step_min = 60

# สร้างกริดที่ anchor ตามจุดเริ่ม (ถ้าเริ่มที่ :30 กริดจะเป็น 00:30, 01:30, ...)
start = tmp.index[0]
end   = tmp.index[-1]
rng = pd.date_range(start=start, end=end, freq=f'{step_min}T')

# รีอินเด็กซ์ไปยังกริดนี้ (จะไม่สร้าง :00 ถ้า start อยู่ที่ :30)
ser = tmp.reindex(rng)

# เติมเฉพาะช่องว่าง (เพื่อโมเดล) + กันค่าติดลบ
ser[TARGET_COL] = ser[TARGET_COL].interpolate(method='time', limit_direction='both').clip(lower=0)

# กลับเป็น DataFrame พร้อมคอลัมน์เวลา 'DateTime'
df = ser.reset_index().rename(columns={'index': 'DateTime'})
print(f'ความถี่: ทุก {step_min} นาที | anchor นาที = {df["DateTime"].dt.minute.mode().iloc[0]}')

# ========== 4) ฟีเจอร์เวลา (ใช้เฉพาะวันที่/เวลา) ==========
df['hour']    = df['DateTime'].dt.hour
df['minute']  = df['DateTime'].dt.minute
df['tod_min'] = df['hour'] * 60 + df['minute']            # นาทีในวัน (0..1439)
df['doy']     = df['DateTime'].dt.dayofyear               # วันลำดับที่ในปี

# วัฏจักรรายวัน/รายปี
df['sin_tod'] = np.sin(2*np.pi*df['tod_min'] / 1440.0)
df['cos_tod'] = np.cos(2*np.pi*df['tod_min'] / 1440.0)
df['sin_doy'] = np.sin(2*np.pi*df['doy']     / 365.0)
df['cos_doy'] = np.cos(2*np.pi*df['doy']     / 365.0)

exo_cols = ['sin_tod','cos_tod','sin_doy','cos_doy']
exo = df[exo_cols].to_numpy().astype('float32')
y_all = df[TARGET_COL].to_numpy().astype('float32')

# ========== 5) ฟังก์ชันสร้าง X,y แบบ NARX ==========
def make_narx_xy(y, exo_mat, P=24, include_current_x=True, Q=0):
    """
    X(t) = [ y(t-1..t-P), exo(t), exo(t-1..t-Q) ],  y_target = y(t)
    """
    assert len(y) == len(exo_mat)
    N, d = exo_mat.shape
    start = max(P, Q)
    X_list, y_list = [], []
    for t in range(start, N):
        feats = []
        for i in range(1, P+1):   # y-lags
            feats.append(y[t - i])
        if include_current_x:     # exo(t)
            feats.extend(exo_mat[t])
        for j in range(1, Q+1):   # exo-lags
            feats.extend(exo_mat[t - j])
        X_list.append(feats)
        y_list.append(y[t])
    return np.array(X_list, dtype='float32'), np.array(y_list, dtype='float32')

# ตั้ง P = จำนวนจุดใน 24 ชั่วโมง (เช่น 60 นาที -> 24, 30 นาที -> 48)
P = max(4, int(24*60 // step_min))
Q = 0

X, y = make_narx_xy(y_all, exo, P=P, include_current_x=True, Q=Q)
print(f'WINDOW (P) = {P} จุด (~{P*step_min/60:.1f} ชม.)')
print(f'จำนวนตัวอย่างหลังทำ NARX: {len(y)}')

# ========== 6) แบ่ง train/test (80/20) ==========
split_idx = int(len(X) * (1 - TEST_RATIO))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# เวลาของ y(t) ที่เป็น target
start_idx = max(P, Q)
all_times  = df['DateTime'].iloc[start_idx:].reset_index(drop=True)
test_times = all_times.iloc[split_idx:].reset_index(drop=True)
assert len(test_times) == len(y_test), (len(test_times), len(y_test))

# ========== 7) สเกลข้อมูล ==========
x_scaler = StandardScaler()
y_scaler = MinMaxScaler(feature_range=(0.0, 1.0))

X_train_s = x_scaler.fit_transform(X_train)
X_test_s  = x_scaler.transform(X_test)

y_train_s = y_scaler.fit_transform(y_train.reshape(-1,1)).ravel()
y_test_s  = y_scaler.transform(y_test.reshape(-1,1)).ravel()

# ========== 8) โมเดล ANN ==========
tf.random.set_seed(SEED); np.random.seed(SEED)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_s.shape[1],)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')  # 0..1
])
model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss='mse', metrics=['mae'])

es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    X_train_s, y_train_s,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=False,
    callbacks=[es],
    verbose=1
)

# ========== 9) พยากรณ์ + ย้อนสเกล ==========
y_pred_s = model.predict(X_test_s).ravel()
y_pred   = y_scaler.inverse_transform(y_pred_s.reshape(-1,1)).ravel()
y_pred   = np.maximum(y_pred, 0.0)

# ========== 10) ชี้วัด ==========
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Test MAE:  {mae:.3f}")
print(f"Test RMSE: {rmse:.3f}")

# ========== 10.1) เตรียม actual จาก "ไฟล์เดิม" ด้วย nearest match + tolerance ==========
# โหลดไฟล์ดิบอีกครั้ง (ป้องกันผลกระทบจากการกริด/เติมค่า)
raw_src = pd.read_csv(CSV_PATH, low_memory=False)
raw_src['timestamp'] = pd.to_datetime(
    raw_src[DATE_COL].astype(str) + ' ' + raw_src[TIME_COL].astype(str),
    errors='coerce'
)
raw_src[TARGET_COL] = pd.to_numeric(raw_src[TARGET_COL], errors='coerce')
raw_src = (raw_src.dropna(subset=['timestamp', TARGET_COL])
                   .sort_values('timestamp')
                   .drop_duplicates(subset=['timestamp'], keep='last'))

# ถ้าในไฟล์ดิบมีทั้ง :00 และ :30 แต่ต้องการเทียบเฉพาะ :30 ให้เปิดบรรทัดนี้
# raw_src = raw_src[raw_src['timestamp'].dt.minute == 30]

# สร้างตารางเวลา test สำหรับ join แบบ asof (nearest)
test_df = pd.DataFrame({'DateTime': test_times})

# merge_asof: จับคู่เวลาใกล้สุด ภายใน tolerance = 2 นาที
merged = pd.merge_asof(
    test_df.sort_values('DateTime'),
    raw_src[['timestamp', TARGET_COL]].rename(columns={
        'timestamp': 'raw_timestamp',
        TARGET_COL: 'Power_actual_raw'
    }).sort_values('raw_timestamp'),
    left_on='DateTime', right_on='raw_timestamp',
    direction='nearest',
    tolerance=pd.Timedelta('2min')   # ปรับได้ เช่น '1min' หรือ '30s'
)

# ดึงค่าและธงบอกว่าหาไม่เจอ (เกิน tolerance หรือเวลาคนละฝั่ง)
raw_actual = merged['Power_actual_raw'].to_numpy()
raw_missing = merged['Power_actual_raw'].isna().to_numpy()
merged['delta_sec'] = (merged['DateTime'] - merged['raw_timestamp']).dt.total_seconds().abs()

# ค่าที่เข้าโมเดล (หลังกริด/เติมค่า) = y_test (คงเดิม)
model_input_actual = y_test.copy()

# ========== 10.2) Export CSV (แก้เวอร์ชันที่ถูกต้อง) ==========
out = pd.DataFrame({
    'DateTime': test_times.dt.strftime('%Y-%m-%d %H:%M'),
    f'{TARGET_COL}_actual_raw': raw_actual,   # ค่าจริงจากไฟล์ดิบ (จับคู่เวลาแบบ nearest + tolerance แล้ว)
    f'{TARGET_COL}_pred': y_pred              # ค่าทำนายของโมเดล (เทสเซ็ต)
})

# (ถ้าอยากพกธงและส่วนต่างเวลาไว้ตรวจสอบด้วย ให้เติมสองคอลัมน์นี้)
# out['raw_missing'] = raw_missing
# out['delta_sec'] = merged['delta_sec']

save_path = 'test_results.csv'
out.to_csv(save_path, index=False, encoding='utf-8-sig')
print('Saved test CSV ->', os.path.abspath(save_path))


# ========== 11) พล็อต ==========
plt.figure()
plt.plot(test_times, y_pred, label='Predicted (NARX-ANN)')
plt.plot(test_times, y_test, label='Actual (model input)', linestyle='--')
plt.title('Solar Power: NARX-ANN (export with raw actuals)')
plt.xlabel('Time')
plt.ylabel(TARGET_COL)
plt.legend()
plt.gcf().autofmt_xdate()
plt.tight_layout()
plt.show()
