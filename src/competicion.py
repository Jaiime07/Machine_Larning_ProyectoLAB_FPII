import os
import random
import pandas as pd
from factoria import FactoriaCSV
from modelos import Clasificador_kNN, Regresor_kNN
from preprocesado import NormalizadorMaxMin, NormalizadorZ_Score
from validacion import ValidacionClasificacion, ValidacionRegresion

def preparar_datasets_uci():
    """Descarga y formatea los datasets de la UCI para nuestra FactoriaCSV."""
    os.makedirs("data/datasets", exist_ok=True)
    
    # 1. Breast Cancer Wisconsin (Clasificación)
    ruta_cancer = "data/datasets/breast_cancer.csv"
    if not os.path.exists(ruta_cancer):
        print("📥 Descargando Breast Cancer Wisconsin...")
        url_cancer = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
        df_cancer = pd.read_csv(url_cancer, header=None)
        df_cancer = df_cancer.drop(columns=[0]) # Quitamos el ID
        objetivo = df_cancer.pop(1)
        df_cancer['Target'] = objetivo
        df_cancer.to_csv(ruta_cancer, index=False)
        
    # 2. Concrete Compressive Strength (Regresión)
    ruta_concrete = "data/datasets/concrete.csv"
    if not os.path.exists(ruta_concrete):
        print("📥 Descargando Concrete Compressive Strength...")
        url_concrete = "https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/compressive/Concrete_Data.xls"
        df_concrete = pd.read_excel(url_concrete)
        df_concrete.to_csv(ruta_concrete, index=False)

    return ruta_cancer, ruta_concrete

def buscar_mejores_hiperparametros(dataset, es_clasificacion):
    """
    Versión GRID SEARCH (Fuerza Bruta) recuperada.
    Garantiza encontrar la mejor combinación exacta sin depender de la suerte.
    """
    lista_k = [1, 3, 5, 7, 9, 11]
    
    lista_preprocesados = [
        ("Sin Normalizar", None),
        ("MaxMin", NormalizadorMaxMin()),
        ("Z-Score", NormalizadorZ_Score())
    ]
    
    # Generamos unos pesos aleatorios
    num_atributos = len(dataset.registros[0].atributos)
    pesos_aleatorios = [random.uniform(0.1, 1.0) for _ in range(num_atributos)]
    
    lista_distancias = [
        ("euclídea", None),
        ("manhattan", None),
        ("ponderada", pesos_aleatorios)
    ]

    validador = ValidacionClasificacion() if es_clasificacion else ValidacionRegresion()
    metrica_elegida = "accuracy" if es_clasificacion else "mse"
    
    mejor_nota = 0.0 if es_clasificacion else float('inf')
    mejor_combinacion = {}
    mejor_modelo_nombre = ""

    total_k = len(lista_k) * len(lista_preprocesados) * len(lista_distancias)
    print(f"🔄 Evaluando metódicamente {total_k} combinaciones (Grid Search)...")

    # =================================================================
    # BUCLE 1: FUERZA BRUTA PARA K-NN
    # =================================================================
    for k in lista_k:
        for nombre_prep, preprocesador in lista_preprocesados:
            for nombre_dist, pesos in lista_distancias:
                
                if es_clasificacion:
                    modelo = Clasificador_kNN(k=k, distancia=nombre_dist, pesos=pesos)
                else:
                    modelo = Regresor_kNN(k=k, distancia=nombre_dist, pesos=pesos)
                
                nota = validador.validacion_cruzada(
                    modelo=modelo, dataset=dataset, m_bolsas=5, 
                    normalizacion=preprocesador, metrica=metrica_elegida, shuffle=False
                )
                
                es_mejor = (nota > mejor_nota) if es_clasificacion else (nota < mejor_nota)
                if es_mejor:
                    mejor_nota = nota
                    mejor_modelo_nombre = "k-NN"
                    mejor_combinacion = {
                        "k": k, "preprocesamiento": nombre_prep, "distancia": nombre_dist
                    }

    # =================================================================
    # BUCLE 2: FUERZA BRUTA PARA REGRESIÓN LINEAL (Solo si es regresión)
    # =================================================================
    if not es_clasificacion:
        from modelos import Regresor_lineal_multiple
        
        lista_lr = [0.1, 0.01, 0.001]
        lista_epochs = [500, 1000]
        total_lin = len(lista_lr) * len(lista_epochs) * 2
        print(f"🔄 Evaluando {total_lin} combinaciones para Regresión Lineal...")
        
        for lr in lista_lr:
            for ep in lista_epochs:
                for nombre_prep, preprocesador in lista_preprocesados:
                    if preprocesador is None: continue 
                    
                    modelo_lin = Regresor_lineal_multiple(learning_rate=lr, epochs=ep)
                    nota = validador.validacion_cruzada(
                        modelo=modelo_lin, dataset=dataset, m_bolsas=5, 
                        normalizacion=preprocesador, metrica=metrica_elegida, shuffle=False
                    )
                    
                    if nota < mejor_nota:
                        mejor_nota = nota
                        mejor_modelo_nombre = "Regresión Lineal Múltiple"
                        mejor_combinacion = {
                            "Learning rate": lr, "Epochs": ep, "preprocesamiento": nombre_prep
                        }

    mejor_combinacion["Algoritmo"] = mejor_modelo_nombre
    return mejor_nota, mejor_combinacion


def main():
    print("🏆 INICIANDO COMPETICIÓN DE HYPERPARAMETER TUNING 🏆\n")
    
    ruta_cancer, ruta_concrete = preparar_datasets_uci()
    
    ds_cancer = FactoriaCSV.crear_dataset_clasificacion(ruta_cancer)
    ds_concrete = FactoriaCSV.crear_dataset_regresion(ruta_concrete)
    
    # ==========================================
    # COMPETICIÓN 1: CLASIFICACIÓN (Cáncer)
    # ==========================================
    print("\n" + "="*50)
    print("🩺 DATASET: Breast Cancer Wisconsin (Clasificación)")
    print("="*50)
    mejor_acc, comb_cancer = buscar_mejores_hiperparametros(ds_cancer, es_clasificacion=True)
    
    print("\n🎉 ¡GANADOR CLASIFICACIÓN! 🎉")
    print(f"⭐ Mejor Accuracy: {mejor_acc:.2f}%")
    print(f"   -> Algoritmo: {comb_cancer.pop('Algoritmo', 'Desconocido')}")
    for clave, valor in comb_cancer.items():
        print(f"   -> {clave.capitalize()}: {valor}")

    # ==========================================
    # COMPETICIÓN 2: REGRESIÓN (Concreto)
    # ==========================================
    print("\n" + "="*50)
    print("🏗️ DATASET: Concrete Compressive Strength (Regresión)")
    print("="*50)
    mejor_mse, comb_concrete = buscar_mejores_hiperparametros(ds_concrete, es_clasificacion=False)
    
    print("\n🎉 ¡GANADOR REGRESIÓN! 🎉")
    print(f"⭐ Mejor Error MSE: {mejor_mse:.2f}")
    print(f"   -> Algoritmo: {comb_concrete.pop('Algoritmo', 'Desconocido')}")
    for clave, valor in comb_concrete.items():
        print(f"   -> {clave.capitalize()}: {valor}")

if __name__ == "__main__":
    main()