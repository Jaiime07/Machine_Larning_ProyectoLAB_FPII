from abc import ABC, abstractmethod
from typing import List
from dataset import DataSet
from registro import Registro

# Con las clases Normalizador... pretendemos mejorar la calidad de los datos dependiendo del modelo de ML que usemos


# Corrección:
# Debes modificar las clases Registro y DataSet para añadir los métodos: 
# estandarizar para Registro y calcular_medias_desviaciones para DataSet.


class Preprocesamiento(ABC):
    """
    Clase abstracta base para cualquier técnica de preprocesado de datos.
    """
    @abstractmethod
    def ajustar(self, dataset: DataSet) -> None:
        """
        Analiza el DataSet para encontrar los parámetros necesarios 
        (ej: mínimos, máximos, medias, desviaciones).
        """
        pass

    @abstractmethod
    def transformar_registro(self, registro: Registro) -> Registro:
        """
        Aplica la transformación matemática a un solo registro.
        """
        pass

    @abstractmethod
    def transformar_dataSet(self, dataset: DataSet) -> DataSet:
        """
        Aplica la transformación a todo un conjunto de datos.
        """
        pass





class NormalizadorMaxMin(Preprocesamiento):
    """
    Escala los datos basándose en el mínimo y el máximo de cada atributo.
    """
    def __init__(self) -> None:
        # Inicializamos las listas a vacío como pide el PDF
        self.maximos: List[float] = []
        self.minimos: List[float] = []

    def ajustar(self, dataset: DataSet) -> None:
        """
        Calcula las listas de máximos y mínimos mediante la función del DataSet.
        """
        # Aquí reutilizamos el método magistral que analizamos antes
        self.minimos, self.maximos = dataset.calcular_min_max()

    def transformar_registro(self, registro: Registro) -> Registro:
        """
        Devuelve otro registro normalizado usando la función de Registro.
        """
        if not self.maximos or not self.minimos:
            raise ValueError("Debes llamar a 'ajustar' antes de intentar 'transformar'.")
            
        # Reutilizamos el método de la clase Registro
        return registro.normalizar(self.minimos, self.maximos)

    def transformar_dataSet(self, dataset: DataSet) -> DataSet:
        """
        Devuelve un nuevo DataSet con sus registros normalizados.
        """
        if not self.maximos or not self.minimos:
            raise ValueError("Debes llamar a 'ajustar' antes de intentar 'transformar'.")

        registros_normalizados = []
        for registro in dataset.registros:
            # Transformamos uno a uno
            registro_norm = self.transformar_registro(registro)
            registros_normalizados.append(registro_norm)
            
        # Reutilizamos crear_subconjunto para mantener la cabecera y el tipo (Clasificación/Regresión)
        return dataset.crear_subconjunto(registros_normalizados)
    


# =====================================================================
# 3. NORMALIZADOR Z-SCORE (ESTANDARIZACIÓN)
# =====================================================================

class NormalizadorZ_Score(Preprocesamiento):
    """
    Estandariza los atributos para que tengan media 0 y desviación típica 1.
    """
    def __init__(self) -> None:
        # Atributos inicializados a vacío 
        self.medias: List[float] = []
        self.desviaciones: List[float] = []

    def ajustar(self, dataset: DataSet) -> None:
        """
        Calcula las medias y desviaciones mediante el correspondiente método de DataSet.
        """
        self.medias, self.desviaciones = dataset.calcular_medias_desviaciones()

    def transformar_registro(self, registro: Registro) -> Registro:
        """
        Recibe un Registro y devuelve otro estandarizado.
        """
        if not self.medias or not self.desviaciones:
            raise ValueError("Debes llamar a 'ajustar' antes de transformar.")
            
        # Llama a la nueva función que programamos en la clase Registro
        return registro.estandarizar(self.medias, self.desviaciones)

    def transformar_dataSet(self, dataset: DataSet) -> DataSet:
        """
        Recibe un DataSet y devuelve otro con sus registros estandarizados.
        """
        if not self.medias or not self.desviaciones:
            raise ValueError("Debes llamar a 'ajustar' antes de transformar.")

        registros_estandarizados = []
        for registro in dataset.registros:
            # Transformamos registro a registro usando la función anterior
            registros_estandarizados.append(self.transformar_registro(registro))
            
        # Reutilizamos crear_subconjunto para mantener el tipo (Clasificación/Regresión)
        return dataset.crear_subconjunto(registros_estandarizados)