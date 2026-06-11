import json
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler

FILENAME = "aviator_data.json"
SEQ_LEN = 10
MIN_DATA = SEQ_LEN + 1

scaler = MinMaxScaler(feature_range=(0, 1))

# ─── Load / Save ──────────────────────────────────────────────
def load_data():
    try:
        with open(FILENAME, "r") as f:
            return json.load(f)
    except:
        return []

def save_data(data):
    with open(FILENAME, "w") as f:
        json.dump(data, f, indent=2)

# ─── Build Model ──────────────────────────────────────────────
def build_model():
    model = Sequential([
        LSTM(64, activation='tanh', return_sequences=True, input_shape=(SEQ_LEN, 1)),
        Dropout(0.2),
        LSTM(32, activation='tanh'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(0.001), loss='mse')
    return model

# ─── Train ────────────────────────────────────────────────────
def train_model(data, silent=False):
    arr = np.array(data).reshape(-1, 1)
    scaled = scaler.fit_transform(arr).flatten()

    X, y = [], []
    for i in range(len(scaled) - SEQ_LEN):
        X.append(scaled[i:i + SEQ_LEN])
        y.append(scaled[i + SEQ_LEN])

    X = np.array(X).reshape(-1, SEQ_LEN, 1)
    y = np.array(y)

    model = build_model()
    es = EarlyStopping(monitor='loss', patience=30, restore_best_weights=True)
    model.fit(X, y, epochs=500, batch_size=16, callbacks=[es], verbose=0)

    if not silent:
        print("✅ Training selesai!")
    return model

# ─── Predict ──────────────────────────────────────────────────
def predict_next(model, last_n):
    arr = np.array(last_n).reshape(-1, 1)
    scaled = scaler.transform(arr).flatten()
    X = scaled.reshape(1, SEQ_LEN, 1)
    pred_scaled = model.predict(X, verbose=0)
    pred_real = scaler.inverse_transform(pred_scaled)[0][0]
    return max(1.0, float(pred_real))

# ─── Statistik ────────────────────────────────────────────────
def show_stats(data):
    arr = np.array(data)
    print(f"\n📊 Statistik dari {len(data)} putaran:")
    print(f"   Rata-rata : {arr.mean():.2f}x")
    print(f"   Median    : {np.median(arr):.2f}x")
    print(f"   Min       : {arr.min():.2f}x")
    print(f"   Max       : {arr.max():.2f}x")
    print(f"   > 2x      : {(arr > 2).sum()} ({(arr > 2).mean()*100:.1f}%)")
    print(f"   > 5x      : {(arr > 5).sum()} ({(arr > 5).mean()*100:.1f}%)")
    print(f"   > 10x     : {(arr > 10).sum()} ({(arr > 10).mean()*100:.1f}%)")
    print(f"   > 20x     : {(arr > 20).sum()} ({(arr > 20).mean()*100:.1f}%)")

# ─── Main ─────────────────────────────────────────────────────
print("=" * 45)
print("   ✈️  Aviator AI Predictor  |  MaelCorp")
print("=" * 45)

data = load_data()
print(f"📂 Data tersimpan: {len(data)} putaran")

model = None
if len(data) >= MIN_DATA:
    print("🔄 Auto-training dari data tersimpan...")
    model = train_model(data, silent=False)

while True:
    print("\n─── Menu ───────────────────────────────")
    print(" 1. Input multiplier baru + auto-retrain")
    print(" 2. Prediksi multiplier berikutnya")
    print(" 3. Lihat statistik data")
    print(" 4. Retrain manual")
    print(" q. Keluar")
    print("────────────────────────────────────────")
    choice = input("Pilih: ").strip().lower()

    # ── Menu 1: Input + auto retrain ──────────────
    if choice == '1':
        inp = input("Masukkan multiplier baru (pisahkan koma): ")
        try:
            values = [float(x.strip()) for x in inp.split(",")]
            if any(v < 1.0 for v in values):
                print("⚠️  Multiplier tidak boleh < 1.0")
                continue
            data.extend(values)
            save_data(data)
            print(f"✅ {len(values)} data tersimpan. Total: {len(data)}")

            if len(data) >= MIN_DATA:
                print("🔄 Auto-retrain sedang berjalan...")
                model = train_model(data, silent=True)
                print("✅ Model diperbarui!")

                # Langsung prediksi otomatis pakai SEQ_LEN terakhir
                if len(data) >= SEQ_LEN:
                    last_n = data[-SEQ_LEN:]
                    pred = predict_next(model, last_n)
                    print(f"\n🎯 Prediksi putaran berikutnya : {pred:.2f}x")
                    if pred >= 10:
                        print("   🚀 Potensi HIGH multiplier!")
                    elif pred >= 5:
                        print("   📈 Potensi MEDIUM multiplier")
                    else:
                        print("   📉 Prediksi LOW multiplier")
            else:
                print(f"⚠️  Butuh minimal {MIN_DATA} data untuk training.")
        except Exception as e:
            print(f"❌ Input tidak valid: {e}")

    # ── Menu 2: Prediksi manual ────────────────────
    elif choice == '2':
        if model is None:
            print("⚠️  Model belum dilatih. Input data dulu (menu 1).")
            continue
        print(f"Masukkan {SEQ_LEN} multiplier terakhir, pisahkan koma:")
        inp = input("> ")
        try:
            last_n = [float(x.strip()) for x in inp.split(",")]
            if len(last_n) != SEQ_LEN:
                print(f"⚠️  Harus tepat {SEQ_LEN} angka")
                continue
            pred = predict_next(model, last_n)
            print(f"\n🎯 Prediksi multiplier berikutnya : {pred:.2f}x")
            if pred >= 10:
                print("   🚀 Potensi HIGH multiplier!")
            elif pred >= 5:
                print("   📈 Potensi MEDIUM multiplier")
            else:
                print("   📉 Prediksi LOW multiplier")
        except Exception as e:
            print(f"❌ Input tidak valid: {e}")

    # ── Menu 3: Statistik ──────────────────────────
    elif choice == '3':
        if len(data) == 0:
            print("⚠️  Belum ada data.")
        else:
            show_stats(data)

    # ── Menu 4: Retrain manual ─────────────────────
    elif choice == '4':
        if len(data) < MIN_DATA:
            print(f"⚠️  Data tidak cukup (butuh minimal {MIN_DATA})")
        else:
            print("🔄 Retraining...")
            model = train_model(data, silent=False)

    elif choice == 'q':
        print("👋 Bye!")
        break
    else:
        print("⚠️  Pilihan tidak dikenali")
