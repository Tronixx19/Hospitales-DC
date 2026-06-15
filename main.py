import pandas as pd
import numpy as np
import re
import unicodedata

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ==================================================
# 1. CARGA DE DATOS
# ==================================================

archivo = "indicadores_rem20_20260525.csv"

print("\nCargando datos...")
df = pd.read_csv(archivo, sep=";")
print("Registros iniciales:", len(df))

# ==================================================
# 1.5 LIMPIEZA DE NOMBRES DE HOSPITALES (VERSION BLINDADA)
# ==================================================
print("Limpiando y unificando nombres de establecimientos...")

def limpiar_hospital(texto):
    if pd.isna(texto):
        return texto
    
    # 1. Estandarización inicial básica
    texto = str(texto).upper()
    texto = ''.join(c for c in unicodedata.normalize('NFD', texto) if unicodedata.category(c) != 'Mn')
    texto = texto.replace(".", "").replace("-", " ")
    texto = texto.replace(" (D)", "").replace("(D)", "")
    
    # 2. FILTRO RADICAL DE PALABRAS CLAVE (Inmune a caracteres invisibles)
    if "LA FLORIDA" in texto:
        return "HOSPITAL CLINICO METROPOLITANO LA FLORIDA"
        
    if "EL CARMEN" in texto and ("METROPOLITANO" in texto or "FERRADA" in texto or "VALENTIN" in texto):
        return "HOSPITAL CLINICO METROPOLITANO EL CARMEN"
        
    if "SAN BORJA" in texto:
        return "HOSPITAL CLINICO SAN BORJA ARRIARAN"
        
    if "PARROQUIAL" in texto and "SAN BERNARDO" in texto:
        return "HOSPITAL PARROQUIAL DE SAN BERNARDO"
        
    if "ALEJANDRO DEL RIO" in texto or "ASISTENCIA PUBLICA" in texto:
        return "HOSPITAL DE URGENCIA ASISTENCIA PUBLICA DR ALEJANDRO DEL RIO"
        
    if "DEL SALVADOR" in texto and "SANTIAGO" in texto:
        return "HOSPITAL DEL SALVADOR DE SANTIAGO"
        
    if "CALVO MACKENNA" in texto:
        return "HOSPITAL DE NINOS DR LUIS CALVO MACKENNA"
        
    if "ROBERTO DEL RIO" in texto:
        return "HOSPITAL CLINICO DE NINOS DR ROBERTO DEL RIO"

    # 3. Limpieza estándar para hospitales del resto de las regiones
    texto = texto.replace("HOSPITAL COMUNITARIO Y FAMILIAR DE ", "HOSPITAL DE ")
    texto = texto.replace("HOSPITAL FAMILIAR Y COMUNITARIO DE ", "HOSPITAL DE ")
    texto = texto.replace("HOSPITAL COMUNITARIO DE ", "HOSPITAL DE ")
    texto = texto.replace("HOSPITAL COMUNITARIO DR ", "HOSPITAL DR ")
    
    # Convertir formatos de paréntesis remanentes a la estructura "DE"
    texto = re.sub(r'\s*\(([^,]+)\)', r' DE \1', texto)
    texto = texto.replace(" DE DE ", " DE ")
    
    # Correcciones ortográficas específicas detectadas en regiones
    if "SOCORRRO" in texto: texto = texto.replace("SOCORRRO", "SOCORRO")
    if "PUERTO AISEN" in texto: texto = texto.replace("PUERTO AISEN", "PUERTO AYSEN")
    if "ELORZA CORTEZ" in texto: texto = texto.replace("ELORZA CORTEZ", "ELORZA CORTES")
    if "GODOY PENA" in texto: texto = texto.replace("GODOY PENA", "GODOY")
    if "CREVANI" in texto: texto = texto.replace("CREVANI", "CREVANNI")
    
    return re.sub(r'\s+', ' ', texto).strip()

# Aplicamos la función modificada
df["ESTABLECIMIENTO"] = df["ESTABLECIMIENTO"].apply(limpiar_hospital)

# ==================================================
# 2. FECHA Y ORDENAMIENTO
# ==================================================

df["FECHA"] = pd.to_datetime(
    df["PERIODO"].astype(str) + "-" + df["MES"].astype(str) + "-01"
)

df = df.sort_values(["ESTABLECIMIENTO", "AREA_FUNCIONAL", "FECHA"])

# ==================================================
# 3. CREACIÓN DE 12 LAGS (ESTACIONALIDAD COMPLETA)
# ==================================================
print("Generando variables históricas (Lags 1 a 36)...")

for lag in range(1, 37):
    df[f"LAG_{lag}"] = (
        df.groupby(["ESTABLECIMIENTO", "AREA_FUNCIONAL"])["DIAS_CAMAS_OCUPADAS"]
        .shift(lag)
    )

# Al hacer dropna() perderemos el primer año de registros por hospital, 
# pero ganamos un año completo de contexto temporal.
df_modelo = df.dropna().copy()
print("Datos utilizables para entrenamiento:", len(df_modelo))

# ==================================================
# 4. FEATURES Y TARGET
# ==================================================

features = [
    "DIAS_CAMAS_DISPONIBLES",
    "NUMERO_EGRESOS",
    "TRASLADOS",
    "PROMEDIO_DIAS_ESTADA",
    "INDICE_ROTACION",
    "LETALIDAD"
] 
# Agregamos los 12 lags dinámicamente a la lista de features
features += [f"LAG_{i}" for i in range(1, 13)]

target = "DIAS_CAMAS_OCUPADAS"

X = df_modelo[features]
y = df_modelo[target]

# ==================================================
# 5. SPLIT Y ENTRENAMIENTO
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

modelo = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8,
    colsample_bytree=0.8,
    random_state=42
)

print("\nEntrenando modelo XGBoost...")
modelo.fit(X_train, y_train)

# ==================================================
# 6. EVALUACION GLOBAL
# ==================================================

pred = modelo.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

print("\n" + "=" * 60)
print("RENDIMIENTO DEL MODELO")
print("=" * 60)
print(f"MAE  : {mae:.2f} camas de error promedio")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.4f}")

# ==================================================
# 7. MAQUINA DE ESTADOS Y DOTACION
# ==================================================

def clasificar_estado(indice):
    if indice < 60: return "BAJA"
    elif indice < 80: return "NORMAL"
    elif indice < 95: return "ALTA"
    else: return "SATURADA"

df_modelo["ESTADO"] = df_modelo["INDICE_OCUPACIONAL"].apply(clasificar_estado)
df_modelo["DOTACION_ESTIMADA"] = (df_modelo["DIAS_CAMAS_OCUPADAS"] / 30) * 4

# ==================================================
# 8. MENÚ PRINCIPAL E INFERENCIA RECURSIVA
# ==================================================

while True:
    hospitales = sorted(df_modelo["ESTABLECIMIENTO"].dropna().unique())

    print("\n" + "=" * 60)
    print("SELECCION DE HOSPITAL")
    print("=" * 60)

    for i, hospital in enumerate(hospitales, start=1):
        print(f"{i}. {hospital}")
    print("\n0. Salir")

    try:
        op_hospital = int(input("\nSeleccione hospital: "))
        if op_hospital == 0:
            print("\nPrograma finalizado.")
            break

        hospital_sel = hospitales[op_hospital - 1]
        df_hospital = df_modelo[df_modelo["ESTABLECIMIENTO"] == hospital_sel]
        
        areas = sorted(df_hospital["AREA_FUNCIONAL"].unique())

        print("\n" + "=" * 60)
        print("SELECCION DE AREA")
        print("=" * 60)
        
        for i, area in enumerate(areas, start=1):
            print(f"{i}. {area}")

        op_area = int(input("\nSeleccione area: "))
        area_sel = areas[op_area - 1]

        consulta = df_hospital[df_hospital["AREA_FUNCIONAL"] == area_sel]
        ultimo = consulta.iloc[-1]

        # ==========================
        # Predicción Recursiva a 3 Meses
        # ==========================
        
        # Preparamos el input inicial con los últimos datos conocidos
        entrada = pd.DataFrame([ultimo[features]])
        predicciones = []

        for mes_futuro in range(3):
            # 1. El modelo predice el mes siguiente
            pred_actual = modelo.predict(entrada)[0]
            predicciones.append(pred_actual)
            
            # 2. Desplazamos todos los lags un mes hacia atrás
            # Empezamos desde el 12 hacia atrás para no sobrescribir datos
            for i in range(12, 1, -1):
                entrada[f"LAG_{i}"] = entrada[f"LAG_{i-1}"]
            
            # 3. El nuevo LAG_1 es la predicción que acabamos de hacer
            entrada["LAG_1"] = pred_actual

        pred_1, pred_2, pred_3 = predicciones

        # Cálculo de ocupación proyectada basándose en el Mes 3
        ocupacion_futura = (pred_3 / ultimo["DIAS_CAMAS_DISPONIBLES"]) * 100
        estado_futuro = clasificar_estado(ocupacion_futura)

        # ==========================
        # Resultado
        # ==========================
        print("\n" + "=" * 60)
        print("RESULTADO Y PROYECCIÓN")
        print("=" * 60)
        print(f"Hospital: {hospital_sel}")
        print(f"Área: {area_sel}")
        print(f"Índice Ocupacional Actual: {round(ultimo['INDICE_OCUPACIONAL'], 2)}%")
        print(f"Estado Actual: {ultimo['ESTADO']}")
        print(f"Dotación Estimada Actual: {round(ultimo['DOTACION_ESTIMADA'], 2)}")

        print("\n--- PREDICCIÓN CON INTELIGENCIA ARTIFICIAL ---")
        print(f"Mes +1: {pred_1:.1f} camas ocupadas")
        print(f"Mes +2: {pred_2:.1f} camas ocupadas")
        print(f"Mes +3: {pred_3:.1f} camas ocupadas")
        print(f"\nOcupación Proyectada a 3 meses: {ocupacion_futura:.2f}%")
        print(f"Estado Futuro: {estado_futuro}")

        print("\n--- RECOMENDACIÓN ---")
        if estado_futuro == "SATURADA":
            print("RIESGO CRITICO")
            print("- Aumentar camas\n- Reforzar personal\n- Revisar derivaciones")
        elif estado_futuro == "ALTA":
            print("RIESGO MEDIO")
            print("- Reforzar turnos\n- Monitoreo semanal")
        elif estado_futuro == "NORMAL":
            print("Operación estable")
        else:
            print("Existe capacidad disponible")

        input("\nPresione ENTER para continuar...")

    except Exception as e:
        print("\nError detectado:", e)