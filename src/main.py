from factoria import FactoriaCSV, FactoriaXLS
from modelos import Clasificador_kNN, Clasificador_centroide, Regresor_kNN, Regresor_lineal_multiple
from preprocesado import NormalizadorMaxMin, NormalizadorZ_Score
from validacion import ValidacionClasificacion, ValidacionRegresion

def main():
    # 1. CARGA DE DATOS (Usando los nombres exactos de tus métodos actuales)
    print("--- Cargando Datasets ---")
    
    # Aquí llamamos a los métodos específicos de tu factoria.py
    # En este proyecto el Iris está en Excel (iris.xlsx), no en CSV (iris.csv).
    ds_iris = FactoriaXLS.crear_dataset_clasificacion("data/datasets/iris.xlsx")
    ds_diabetes = FactoriaCSV.crear_dataset_regresion("data/datasets/diabetes.csv")
    # 2. DEFINICIÓN DE HERRAMIENTAS
    val_clas = ValidacionClasificacion()
    val_reg = ValidacionRegresion()
    
    norm_mm = NormalizadorMaxMin()
    norm_zs = NormalizadorZ_Score()

    # =====================================================================
    # EXPERIMENTO 1: CLASIFICACIÓN (IRIS)
    # =====================================================================
    print("\n=== EXPERIMENTOS DE CLASIFICACIÓN (IRIS) ===")
    
    knn = Clasificador_kNN(k=3, distancia="euclídea")
    centroide = Clasificador_centroide(distancia="euclídea")

    # Evaluación con Validación Cruzada (Hold-out)
    acc_knn = val_clas.validacion_cruzada(knn, ds_iris, m_bolsas=5, normalizacion=norm_zs)
    print(f"kNN (k=3) con Z-Score:      {acc_knn:.2f}% de acierto")

    acc_cent = val_clas.validacion_cruzada(centroide, ds_iris, m_bolsas=5, normalizacion=norm_mm)
    print(f"Centroide con MaxMin:      {acc_cent:.2f}% de acierto")


    # =====================================================================
    # EXPERIMENTO 2: REGRESIÓN (DIABETES)
    # =====================================================================
    print("\n=== EXPERIMENTOS DE REGRESIÓN (DIABETES) ===")
    
    reg_knn = Regresor_kNN(k=5, distancia="manhattan")
    reg_lineal = Regresor_lineal_multiple(learning_rate=0.001, epochs=2000)

    mae_knn = val_reg.validacion_cruzada(reg_knn, ds_diabetes, m_bolsas=5, normalizacion=norm_mm)
    print(f"kNN Regresor (k=5) + MaxMin: Error medio (MAE) de {mae_knn:.2f}")

    mae_lin = val_reg.validacion_cruzada(reg_lineal, ds_diabetes, m_bolsas=5)
    print(f"Regresión Lineal Múltiple:   Error medio (MAE) de {mae_lin:.2f}")

if __name__ == "__main__":
    main()
