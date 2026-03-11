import math
import random
from abc import ABC, abstractmethod
from typing import List, Optional, Any

from dataset import DataSet
from modelos import Modelo
from preprocesado import Preprocesamiento


class Validacion(ABC):
    @abstractmethod
    def calcular_metricas(self, predichos: List[Any], reales: List[Any], metrica: str = "") -> float:
        pass

    def validacion_simple(self, modelo: Modelo, dataset: DataSet, porcentaje_train: float, normalizacion: Optional[Preprocesamiento] = None, metrica: str = "") -> float:
        registros = dataset.registros.copy()
        random.shuffle(registros)
        
        corte = int(len(registros) * porcentaje_train)
        registros_train = registros[:corte]
        registros_test = registros[corte:]
        
        dataset_train = dataset.crear_subconjunto(registros_train)
        dataset_test = dataset.crear_subconjunto(registros_test)
        
        if normalizacion is not None:
            normalizacion.ajustar(dataset_train)
            dataset_train = normalizacion.transformar_dataSet(dataset_train)
            dataset_test = normalizacion.transformar_dataSet(dataset_test)
            
        modelo.entrenar(dataset_train)
        
        predichos = []
        reales = []
        for registro in dataset_test.registros:
            predichos.append(modelo.predecir(registro))
            reales.append(registro.objetivo)
            
        return self.calcular_metricas(predichos, reales, metrica)

    def validacion_cruzada(self, modelo: Modelo, dataset: DataSet, m_bolsas: int, normalizacion: Optional[Preprocesamiento] = None, metrica: str = "") -> float:
        registros = dataset.registros.copy()
        random.shuffle(registros)
        
        tamaño_bolsa = len(registros) // m_bolsas
        bolsas = []
        for i in range(m_bolsas):
            inicio = i * tamaño_bolsa
            fin = (i + 1) * tamaño_bolsa if i < m_bolsas - 1 else len(registros)
            bolsas.append(registros[inicio:fin])
            
        metricas_ejecuciones = []
        
        for i in range(m_bolsas):
            registros_test = bolsas[i]
            
            registros_train = []
            for j in range(m_bolsas):
                if j != i:
                    registros_train.extend(bolsas[j])
                    
            dataset_train = dataset.crear_subconjunto(registros_train)
            dataset_test = dataset.crear_subconjunto(registros_test)
            
            if normalizacion is not None:
                normalizacion.ajustar(dataset_train)
                dataset_train = normalizacion.transformar_dataSet(dataset_train)
                dataset_test = normalizacion.transformar_dataSet(dataset_test)
                
            modelo.entrenar(dataset_train)
            
            predichos = []
            reales = []
            for registro in dataset_test.registros:
                predichos.append(modelo.predecir(registro))
                reales.append(registro.objetivo)
                
            metrica_ronda = self.calcular_metricas(predichos, reales, metrica)
            metricas_ejecuciones.append(metrica_ronda)
            
        return sum(metricas_ejecuciones) / len(metricas_ejecuciones)


class ValidacionClasificacion(Validacion):
    def calcular_metricas(self, predichos: List[str], reales: List[str], metrica: str = "accuracy") -> float:
        if not predichos: return 0.0
        metrica = metrica.lower()
        if metrica == "error_rate":
            errores = sum(1 for p, r in zip(predichos, reales) if p != r)
            return (errores / len(predichos)) * 100
            
        aciertos = sum(1 for p, r in zip(predichos, reales) if p == r)
        return (aciertos / len(predichos)) * 100 


class ValidacionRegresion(Validacion):
    def calcular_metricas(self, predichos: List[float], reales: List[float], metrica: str = "mae") -> float:
        if not predichos: return 0.0
        metrica = metrica.lower()
        if metrica == "mse":
            errores_cuadraticos = [(p - r) ** 2 for p, r in zip(predichos, reales)]
            return sum(errores_cuadraticos) / len(errores_cuadraticos)
        elif metrica == "rmse":
            errores_cuadraticos = [(p - r) ** 2 for p, r in zip(predichos, reales)]
            mse = sum(errores_cuadraticos) / len(errores_cuadraticos)
            return math.sqrt(mse)
            
        errores = [abs(p - r) for p, r in zip(predichos, reales)]
        return sum(errores) / len(errores)



# =====================================================================
# NUEVA CLASE ETAPA 10
# =====================================================================

class SeleccionAtributos:
    """
    Técnicas de selección de características (Feature Selection).
    """
    def seleccion_correlacion(self, dataset: DataSet, p: float) -> List[int]:
        """
        Recibe un porcentaje 'p' (ej: 50 para el top 50%) y devuelve los índices 
        de los atributos que tienen mayor correlación de Pearson con el objetivo.
        Nota: Al requerir cálculos matemáticos sobre el objetivo, está pensado para Regresión.
        """
        if not dataset.registros:
            return []
            
        # Nos aseguramos de que el objetivo sea numérico (Regresión)
        if isinstance(dataset.registros[0].objetivo, str):
            raise TypeError("Error: La correlación de Pearson necesita que la etiqueta objetivo sea numérica.")


        num_atributos = len(dataset.registros[0].atributos)
        n = len(dataset.registros)

        # 1. Extraer todos los valores Y (El objetivo de todos los registros)
        valores_Y = [reg.objetivo for reg in dataset.registros]
        media_Y = sum(valores_Y) / n

        correlaciones = []
        
        # 2. Calcular Pearson para cada columna (atributo X) frente a Y
        for i in range(num_atributos):
            valores_X = [reg.atributos[i] for reg in dataset.registros]
            media_X = sum(valores_X) / n
            
            numerador = sum((valores_X[j] - media_X) * (valores_Y[j] - media_Y) for j in range(n))
            
            sum_sq_x = sum((valores_X[j] - media_X)**2 for j in range(n))
            sum_sq_y = sum((valores_Y[j] - media_Y)**2 for j in range(n))
            
            denominador = math.sqrt(sum_sq_x * sum_sq_y)
            
            if denominador == 0:
                r = 0.0
            else:
                # Nos interesa la fuerza de la relación, por eso usamos valor absoluto
                r = abs(numerador / denominador)
                
            correlaciones.append((r, i)) # Guardamos Tupla (Correlación, Índice)

        # 3. Ordenamos de mayor a menor correlación
        correlaciones.sort(reverse=True, key=lambda x: x[0])

        # 4. Calculamos con cuántos atributos nos quedamos en base al porcentaje 'p)
        num_a_mantener = max(1, int(num_atributos * (p / 100.0))) # el máximo entre 1 y ...
        
        # 5. Devolvemos solo la lista de los índices "top"
        mejores_indices = [idx for r, idx in correlaciones[:num_a_mantener]]
        return mejores_indices