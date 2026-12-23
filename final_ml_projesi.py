"""
Makine Öğrenmesi Final Ödevi: Uçtan Uca Makine Öğrenmesi Projesi

Amaç:
    Sınıflandırma problemi üzerinde veri inceleme, eksik değer ve aykırı değer
    yönetimi, öznitelik mühendisliği, öznitelik seçimi, train/validation/test
    bölme, en az 3 modelin karşılaştırılması, hiperparametre ayarlama, test
    değerlendirmesi ve açıklanabilirlik adımlarını tek dosyada uygulamak.

Kullanılan Kütüphaneler:
    numpy, pandas, scikit-learn

Çalıştırma Adımları:
    1. pip install -r requirements.txt
    2. python final_ml_projesi.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def main() -> None:
    # 2 & 3. Veri seti oluşturma ve problem tanımı
    # Problem türü: İkili sınıflandırma (hedef: risk_durumu -> 0: düşük risk, 1: yüksek risk)
    np.random.seed(42)
    n_samples = 260

    yas = np.random.randint(20, 65, size=n_samples).astype(float)
    gelir = np.round(np.random.normal(46000, 14500, size=n_samples)).clip(18000, 100000)
    abonelik_ayi = np.random.randint(1, 61, size=n_samples).astype(float)
    destek_talebi = np.random.poisson(lam=1.9, size=n_samples).clip(0, 9).astype(float)
    aylik_harcama = np.round(np.random.normal(850, 320, size=n_samples)).clip(150, 2200)
    sehir = np.random.choice(
        ["Ankara", "Istanbul", "Izmir", "Bursa", "Mersin"],
        size=n_samples,
        p=[0.22, 0.30, 0.18, 0.15, 0.15],
    )
    uyelik_tipi = np.random.choice(
        ["Standart", "Pro", "Kurumsal"],
        size=n_samples,
        p=[0.50, 0.32, 0.18],
    )

    logit = (
        -0.40
        - 0.042 * abonelik_ayi
        + 0.45 * destek_talebi
        - 0.000016 * gelir
        - 0.0008 * aylik_harcama
        + np.where(uyelik_tipi == "Standart", 0.45, np.where(uyelik_tipi == "Pro", 0.0, -0.55))
    )
    prob_risk = 1 / (1 + np.exp(-logit))
    risk_durumu = (np.random.rand(n_samples) < prob_risk).astype(int)

    df = pd.DataFrame({
        "yas": yas,
        "gelir": gelir,
        "abonelik_ayi": abonelik_ayi,
        "destek_talebi": destek_talebi,
        "aylik_harcama": aylik_harcama,
        "sehir": sehir,
        "uyelik_tipi": uyelik_tipi,
        "risk_durumu": risk_durumu,
    })

    # 5. Eksik değer ve 7. aykırı değer senaryosu için kontrollü değerler
    df.loc[np.random.choice(n_samples, size=12, replace=False), "gelir"] = np.nan
    df.loc[np.random.choice(n_samples, size=9, replace=False), "destek_talebi"] = np.nan
    df.loc[np.random.choice(n_samples, size=7, replace=False), "uyelik_tipi"] = np.nan
    df.loc[[3, 19, 44, 88], "aylik_harcama"] = [4900.0, 5400.0, 5100.0, 6200.0]

    # 4. Temel veri inceleme
    print("Problem Turu: Ikili Siniflandirma (hedef: risk_durumu)")
    print("Satir, Sutun:", df.shape)
    print(df.head())
    print("\nVeri Tipleri:")
    print(df.dtypes)
    print("\nTemel Istatistikler:")
    print(df.describe().round(2))
    print("\nHedef Dagilimi:")
    print(df["risk_durumu"].value_counts())

    # 5. Eksik değer kontrolü
    print("\nEksik Deger Sayilari:")
    print(df.isna().sum())
# 7. Aykiri deger inceleme ve sinirlandirma (IQR - aylik_harcama)
    q1 = df["aylik_harcama"].quantile(0.25)
    q3 = df["aylik_harcama"].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    outlier_count = int((df["aylik_harcama"] > upper_bound).sum())
    df["aylik_harcama"] = df["aylik_harcama"].clip(upper=upper_bound)
    print(f"\nAykiri Deger (aylik_harcama > {upper_bound:.1f}): {outlier_count} adet sinirlandirildi.")

    # 9. En az 2 yeni oznitelik uretme
    df["gelir_abonelik_orani"] = np.round(df["gelir"] / (df["abonelik_ayi"] + 1.0), 2)
    df["destek_talebi_var_mi"] = (df["destek_talebi"].fillna(0) > 0).astype(int)

    # 10. Oznitelik secimi (sayisal degiskenlerin hedefle mutlak korelasyonu)
    numeric_cols = ["yas", "gelir", "abonelik_ayi", "destek_talebi", "aylik_harcama", "gelir_abonelik_orani", "destek_talebi_var_mi"]
    corr_with_target = df[numeric_cols + ["risk_durumu"]].corr(numeric_only=True)["risk_durumu"].drop("risk_durumu").abs().sort_values(ascending=False)
    print("\nHedefle Korelasyon Siralamasi (|r|):")
    print(corr_with_target.round(4))

    # 11. Train / Validation / Test bolme (%60 / %20 / %20, stratify)
    X = df.drop(columns=["risk_durumu"])
    y = df["risk_durumu"]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )
    print(f"\nBolunme -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # 6 & 8. On isleme pipeline'i (One-Hot Encoding + SimpleImputer + StandardScaler)
    numeric_features = [
        "yas",
        "gelir",
        "abonelik_ayi",
        "destek_talebi",
        "aylik_harcama",
        "gelir_abonelik_orani",
        "destek_talebi_var_mi",
    ]
    categorical_features = ["sehir", "uyelik_tipi"]

    preprocessor = ColumnTransformer(transformers=[
        (
            "num",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            "cat",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_features,
        ),
    ])

    # 12 & 13. En az 3 model egitimi ve Validation karsilastirmasi
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    val_rows = []
    pipelines = {}
    for name, clf in models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        pipelines[name] = pipe
        val_pred = pipe.predict(X_val)
        val_rows.append({
            "Model": name,
            "Val_Accuracy": accuracy_score(y_val, val_pred),
            "Val_Precision": precision_score(y_val, val_pred, zero_division=0),
            "Val_Recall": recall_score(y_val, val_pred, zero_division=0),
            "Val_F1": f1_score(y_val, val_pred, zero_division=0),
        })

    val_df = pd.DataFrame(val_rows).sort_values(by="Val_F1", ascending=False)
    print("\n=== VALIDATION KARSILASTIRMA ===")
    print(val_df.to_string(index=False))

    # 14. En iyi model icin GridSearchCV ile hiperparametre ayarlama
    best_model_name = val_df.iloc[0]["Model"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    if best_model_name == "Logistic Regression":
        base_estimator = LogisticRegression(max_iter=1000, random_state=42)
        param_grid = {
            "model__C": [0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"],
        }
    elif best_model_name == "KNN":
        base_estimator = KNeighborsClassifier()
        param_grid = {
            "model__n_neighbors": [3, 5, 7, 11],
            "model__weights": ["uniform", "distance"],
        }
    else:
        base_estimator = RandomForestClassifier(random_state=42)
        param_grid = {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 4, 8],
            "model__class_weight": [None, "balanced"],
        }

    search_pipe = Pipeline(steps=[("prep", preprocessor), ("model", base_estimator)])
    grid = GridSearchCV(search_pipe, param_grid=param_grid, cv=cv, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)

    best_pipe = grid.best_estimator_
    val_tuned_pred = best_pipe.predict(X_val)
    print(f"\n=== GRIDSEARCHCV ({best_model_name}) ===")
    print("En iyi parametreler:", grid.best_params_)
    print(f"CV En Iyi F1: {grid.best_score_:.4f} | Val Tuned F1: {f1_score(y_val, val_tuned_pred, zero_division=0):.4f}")


    # 15. En iyi modelin Test setinde degerlendirilmesi
    test_pred = best_pipe.predict(X_test)
    print(f"\n=== TEST DEGERLENDIRME ({best_model_name} - Tuned) ===")
    print("Confusion Matrix:\n", confusion_matrix(y_test, test_pred))
    print(f"Accuracy : {accuracy_score(y_test, test_pred):.4f}")
    print(f"Precision: {precision_score(y_test, test_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, test_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_test, test_pred, zero_division=0):.4f}")

    # 16. Sonuc yorumu ve sinirliliklar
    print("\n=== YORUM VE SINIRLILIKLAR ===")
    print(
        f"Validation F1 ve GridSearchCV sonuclarina gore secilen model {best_model_name} oldu. "
        "Sinirliliklar: sentetik veri seti gercek dunya karmasikligini tam yansitmayabilir, "
        "sinif dengesizligi azinlik sinifta recall'i sinirlayabilir ve tek bolunme yerine "
        "tekrarli CV daha saglam bir olcum saglar."
    )

    # 17. Bonus: Aciklanabilirlik (feature importance veya katsayi yorumu)
    prep_fitted = best_pipe.named_steps["prep"]
    model_fitted = best_pipe.named_steps["model"]
    feature_names = prep_fitted.get_feature_names_out()

    print("\n=== ACIKLANABILIRLIK (BONUS) ===")
    if hasattr(model_fitted, "coef_"):
        coefs = pd.Series(model_fitted.coef_[0], index=feature_names)
        top_idx = coefs.abs().sort_values(ascending=False).head(8).index
        print("En etkili katsayilar (|coef|):")
        print(coefs.loc[top_idx].round(4))
    elif hasattr(model_fitted, "feature_importances_"):
        imps = pd.Series(model_fitted.feature_importances_, index=feature_names)
        print("En onemli ozellikler:")
        print(imps.sort_values(ascending=False).head(8).round(4))
    else:
        print("Secilen model dogrudan katsayi veya feature_importances desteklemiyor.")

if __name__ == "__main__":
    main()