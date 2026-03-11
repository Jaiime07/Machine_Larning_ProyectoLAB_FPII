import random
from abc import ABC, abstractmethod
from typing import List, Optional, Any

# Importamos nuestras clases de otros módulos
from dataset import DataSet
from modelos import Modelo
from preprocesado import Preprocesamiento


class Validacion(ABC):
    """
    Clase abstracta base para evaluar el rendimiento de los modelos.
    """
    
    @abstractmethod
    def calcular_metricas(self, predichos: List[Any], reales: List[Any]) -> float:
        """
        Recibe las predicciones del modelo y las respuestas correctas para calcular la nota.
        """
        pass


    def validacion_simple(self, modelo: Modelo, dataset: DataSet, porcentaje_train: float, normalizacion: Optional[Preprocesamiento] = None) -> float:
        """
        Método Hold-Out: Divide los datos en Train y Test según un porcentaje.
        """
        # 1. Barajamos los datos aleatoriamente para que el reparto sea justo
        registros = dataset.registros.copy()
        random.shuffle(registros)
        
        # 2. Cortamos la lista en dos según el porcentaje (ej: 0.8 para 80% train)
        corte = int(len(registros) * porcentaje_train)
        registros_train = registros[:corte]
        registros_test = registros[corte:]
        
        dataset_train = dataset.crear_subconjunto(registros_train)
        dataset_test = dataset.crear_subconjunto(registros_test)
        
        # 3. Aplicamos la normalización si nos la pasan por parámetro
        if normalizacion is not None:
            # ¡OJO! El normalizador SOLO se ajusta (aprende) con los datos de Train
            normalizacion.ajustar(dataset_train)
            dataset_train = normalizacion.transformar_dataSet(dataset_train)
            # Y luego transforma tanto Train como Test usando esa misma regla
            dataset_test = normalizacion.transformar_dataSet(dataset_test)
            
        # 4. Entrenamos (estudia) solo con la parte de Train
        modelo.entrenar(dataset_train)
        
        # 5. Predecimos (hace el examen) con la parte de Test
        predichos = []
        reales = []
        for registro in dataset_test.registros:
            predichos.append(modelo.predecir(registro))
            reales.append(registro.objetivo)
            
        # 6. Devolvemos la nota calculada
        return self.calcular_metricas(predichos, reales)



    def validacion_cruzada(self, modelo: Modelo, dataset: DataSet, m_bolsas: int, normalizacion: Optional[Preprocesamiento] = None) -> float:
        """
        Método Cross-Validation: Divide en 'm' bolsas, entrena con m-1 y testa con 1.
        Repite el proceso rotando la bolsa de test y devuelve la media de las m ejecuciones.
        """
        registros = dataset.registros.copy()
        random.shuffle(registros)
        
        # 1. Troceamos los registros en 'm' bolsas (folds)
        tamaño_bolsa = len(registros) // m_bolsas
        bolsas = []
        for i in range(m_bolsas):
            inicio = i * tamaño_bolsa
            # Si es la última bolsa, metemos todo lo que sobre para no perder datos
            fin = (i + 1) * tamaño_bolsa if i < m_bolsas - 1 else len(registros)
            bolsas.append(registros[inicio:fin])
            
        metricas_ejecuciones = []
        
        # 2. Hacemos 'm' ejecuciones distintas
        for i in range(m_bolsas):
            # La bolsa 'i' es el examen (Test)
            registros_test = bolsas[i]
            
            # El resto de bolsas son el estudio (Train)
            registros_train = []
            for j in range(m_bolsas):
                if j != i:
                    registros_train.extend(bolsas[j])
                    
            dataset_train = dataset.crear_subconjunto(registros_train)
            dataset_test = dataset.crear_subconjunto(registros_test)
            
            # Normalizamos si nos lo piden
            if normalizacion is not None:
                normalizacion.ajustar(dataset_train)
                dataset_train = normalizacion.transformar_dataSet(dataset_train)
                dataset_test = normalizacion.transformar_dataSet(dataset_test)
                
            # Entrenamos y predecimos
            modelo.entrenar(dataset_train)
            
            predichos = []
            reales = []
            for registro in dataset_test.registros:
                predichos.append(modelo.predecir(registro))
                reales.append(registro.objetivo)
                
            # Evaluamos esta ronda concreta y la guardamos
            metrica_ronda = self.calcular_metricas(predichos, reales)
            metricas_ejecuciones.append(metrica_ronda)
            
        # 3. Devolvemos la media aritmética de todas las rondas
        return sum(metricas_ejecuciones) / len(metricas_ejecuciones)



# =====================================================================
# CLASES HIJAS DE VALIDACIÓN
# =====================================================================

class ValidacionClasificacion(Validacion):
    """
    Calcula la métrica Accuracy (Porcentaje de aciertos). Sí o No.
    """
    def calcular_metricas(self, predichos: List[str], reales: List[str]) -> float:
        if not predichos: return 0.0
        aciertos = sum(1 for p, r in zip(predichos, reales) if p == r)
        return (aciertos / len(predichos)) * 100 # Devuelve en formato porcentaje (0 - 100)


class ValidacionRegresion(Validacion):
    """
    Calcula la métrica MAE (Mean Absolute Error - Media de los Errores Absolutos).
    """
    def calcular_metricas(self, predichos: List[float], reales: List[float]) -> float:
        if not predichos: return 0.0
        # MAE: Suma de la diferencia absoluta entre lo predicho y lo real, dividida por el total
        errores = [abs(p - r) for p, r in zip(predichos, reales)]
        return sum(errores) / len(errores)