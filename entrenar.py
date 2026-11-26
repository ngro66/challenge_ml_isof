import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Leer el CSV y limpiar filas con datos faltantes
df = pd.read_csv("sensores_planta.csv")
df = df.dropna()
print(f"Registros válidos: {len(df)}")

# 2. Separar entradas (X) y salida (y)
X = df[["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]]
y = df["estado"]

# 3. Dividir: 80% entrenamiento, 20% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Entrenar el modelo
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 5. Medir la precisión con los datos de prueba
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")

# 6. Exportar el modelo
joblib.dump(modelo, "modelo_mantenimiento.pkl")
print("✅ Modelo exportado como 'modelo_mantenimiento.pkl'")