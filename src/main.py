from factoria import FactoriaCSV, FactoriaXLS
from modelos import Clasificador_kNN, Clasificador_centroide, Regresor_kNN, Regresor_lineal_multiple
from preprocesado import NormalizadorMaxMin, NormalizadorZ_Score, EliminadorAtributosConstantes
from validacion import ValidacionClasificacion, ValidacionRegresion, SeleccionAtributos

def main():
    print("="*70)
    print("🚀 INICIANDO EXPERIMENTOS DEL PROYECTO DE MACHINE LEARNING 🚀")
    print("="*70)

    # 1. CARGA DE DATOS
    print("\n[1] Cargando Datasets...")
    try:
        ds_iris = FactoriaXLS.crear_dataset_clasificacion("data/datasets/iris.xlsx")
        print("  ✅ Dataset Iris (Clasificación) cargado con éxito.")
    except Exception as e:
        print(f"  ❌ Error cargando Iris: {e}")
        return

    try:
        ds_diabetes = FactoriaCSV.crear_dataset_regresion("data/datasets/diabetes.csv")
        print("  ✅ Dataset Diabetes (Regresión) cargado con éxito.")
    except Exception as e:
        print(f"  ❌ Error cargando Diabetes: {e}")
        return

    # Instanciamos nuestras herramientas
    val_clas = ValidacionClasificacion()
    val_reg = ValidacionRegresion()
    norm_mm = NormalizadorMaxMin()
    norm_zs = NormalizadorZ_Score()
    elim_const = EliminadorAtributosConstantes()

    # =====================================================================
    # EXPERIMENTO 1: CLASIFICACIÓN (IRIS) - INCLUYE ETAPA 9
    # =====================================================================
    print("\n" + "="*70)
    print("🧪 EXPERIMENTO 1: CLASIFICACIÓN (Dataset Iris)")
    print("="*70)
    
    knn_clas = Clasificador_kNN(k=3, distancia="euclídea")
    centroide = Clasificador_centroide(distancia="euclídea")

    # Validaciones con Accuracy (Aciertos)
    acc_knn = val_clas.validacion_cruzada(knn_clas, ds_iris, m_bolsas=5, normalizacion=norm_zs, metrica="accuracy")
    acc_cent = val_clas.validacion_cruzada(centroide, ds_iris, m_bolsas=5, normalizacion=norm_mm, metrica="accuracy")
    
    # Validaciones con Tasa de Error (Etapa 9)
    err_knn = val_clas.validacion_cruzada(knn_clas, ds_iris, m_bolsas=5, normalizacion=norm_zs, metrica="error_rate")

    print(f"🔹 Clasificador kNN (k=3, Normalización Z-Score):")
    print(f"   -> Aciertos (Accuracy):  {acc_knn:.2f}%")
    print(f"   -> Tasa de Error:        {err_knn:.2f}%")
    
    print(f"\n🔹 Clasificador Centroide (Normalización MaxMin):")
    print(f"   -> Aciertos (Accuracy):  {acc_cent:.2f}%")

    # =====================================================================
    # EXPERIMENTO 2: REGRESIÓN (DIABETES) - INCLUYE ETAPA 9
    # =====================================================================
    print("\n" + "="*70)
    print("🧪 EXPERIMENTO 2: REGRESIÓN (Dataset Diabetes)")
    print("="*70)

    reg_knn = Regresor_kNN(k=5, distancia="manhattan")
    reg_lin = Regresor_lineal_multiple(learning_rate=0.001, epochs=1000)

    # Validaciones usando MAE (por defecto) y RMSE (Etapa 9)
    mae_knn = val_reg.validacion_cruzada(reg_knn, ds_diabetes, m_bolsas=5, normalizacion=norm_mm, metrica="mae")
    rmse_knn = val_reg.validacion_cruzada(reg_knn, ds_diabetes, m_bolsas=5, normalizacion=norm_mm, metrica="rmse")
    
    # Para el lineal pasamos MaxMin para ayudar a la convergencia
    mae_lin = val_reg.validacion_cruzada(reg_lin, ds_diabetes, m_bolsas=5, normalizacion=norm_mm, metrica="mae")

    print(f"🔹 Regresor kNN (k=5, Manhattan, Normalización MaxMin):")
    print(f"   -> Error MAE:   {mae_knn:.2f}")
    print(f"   -> Error RMSE:  {rmse_knn:.2f}")

    print(f"\n🔹 Regresor Lineal Múltiple (Gradiente Descendente):")
    print(f"   -> Error MAE:   {mae_lin:.2f}")

    # =====================================================================
    # EXPERIMENTO 3: PREPROCESADOS AVANZADOS (ETAPA 10)
    # =====================================================================
    print("\n" + "="*70)
    print("🧪 EXPERIMENTO 3: SELECCIÓN DE ATRIBUTOS (Etapa 10)")
    print("="*70)

    # 3.1. Eliminador de Constantes
    print("🔹 Eliminador de Atributos Constantes en Iris:")
    num_atributos_original = len(ds_iris.registros[0].atributos)
    elim_const.ajustar(ds_iris)
    ds_iris_limpio = elim_const.transformar_dataSet(ds_iris)
    num_atributos_nuevo = len(ds_iris_limpio.registros[0].atributos)
    print(f"   -> Atributos originales:   {num_atributos_original}")
    print(f"   -> Atributos sin varianza: {num_atributos_original - num_atributos_nuevo}")
    print(f"   -> Atributos tras filtro:  {num_atributos_nuevo}")

    # 3.2. Selección por Correlación de Pearson
    print("\n🔹 Selección de Atributos (Pearson) en Diabetes:")
    selector = SeleccionAtributos()
    
    # Pedimos que se quede con el 50% de las columnas que mejor correlacionan con la enfermedad
    mejores_indices = selector.seleccion_correlacion(ds_diabetes, p=50.0)
    
    nombres = ds_diabetes.nombres_atributos
    if nombres:
        mejores_nombres = [nombres[i] for i in mejores_indices]
        print(f"   -> Top 50% de atributos más útiles: {mejores_nombres}")
    else:
        print(f"   -> Índices del Top 50% más útil: {mejores_indices}")

    # Demostración del poder de la Etapa 10: Entrenar el modelo con MENOS datos
    indices_a_eliminar = [i for i in range(len(ds_diabetes.registros[0].atributos)) if i not in mejores_indices]
    ds_diabetes_reducido = ds_diabetes.eliminar_atributos(indices_a_eliminar)
    
    rmse_knn_reducido = val_reg.validacion_cruzada(reg_knn, ds_diabetes_reducido, m_bolsas=5, normalizacion=norm_mm, metrica="rmse")
    
    print("\n🔹 Comparativa de Rendimiento (kNN Regresión):")
    print(f"   -> RMSE usando TODOS los atributos: {rmse_knn:.2f}")
    print(f"   -> RMSE usando SOLO el Top 50%:     {rmse_knn_reducido:.2f}")
    print("   💡 Conclusión: Reducir ruido matemático (columnas inútiles) a veces mantiene")
    print("      o incluso mejora el modelo, haciéndolo además mucho más rápido.")

    print("\n" + "="*70)
    print("🎯 FIN DE LA EJECUCIÓN DEL PROYECTO 🎯")
    print("="*70)

if __name__ == "__main__":
    main()