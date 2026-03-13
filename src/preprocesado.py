from abc import ABC, abstractmethod
from typing import List
from dataset import DataSet
from registro import Registro
 
# En esta sala vamos a mejorar, escalar o borrar datos inútiles.

class Preprocesamiento(ABC):
    '''
    En la Etapa 6, creamos la clase Preprocesamiento como abstracta (ABC) 
    con los métodos ajustar, transformar_registro y transformar_dataSet vacíos.

    Esta clase abstracta actúa como un contrato. Dicta que cualquier técnica de preprocesado que inventes
    en el futuro (ya sea un normalizador, un eliminador de ruido, o lo que sea) está obligada a tener esos
    tres métodos con esos nombres exactos
    '''

    @abstractmethod
    def ajustar(self, dataset: DataSet) -> None:
        pass

    @abstractmethod
    def transformar_registro(self, registro: Registro) -> Registro:
        pass

    @abstractmethod
    def transformar_dataSet(self, dataset: DataSet) -> DataSet:
        pass





class NormalizadorMaxMin(Preprocesamiento):
    def __init__(self) -> None:
        self.maximos: List[float] = []
        self.minimos: List[float] = []

    def ajustar(self, dataset: DataSet) -> None:
        self.minimos, self.maximos = dataset.calcular_min_max()

    def transformar_registro(self, registro: Registro) -> Registro:
        if not self.maximos or not self.minimos:
            raise ValueError("Debes llamar a 'ajustar' antes de intentar 'transformar'.")
        return registro.normalizar(self.minimos, self.maximos)

    def transformar_dataSet(self, dataset: DataSet) -> DataSet:
        if not self.maximos or not self.minimos:
            raise ValueError("Debes llamar a 'ajustar' antes de intentar 'transformar'.")

        registros_normalizados = []
        for registro in dataset.registros:
            registro_norm = self.transformar_registro(registro)
            registros_normalizados.append(registro_norm)
            
        return dataset.crear_subconjunto(registros_normalizados)
    

class NormalizadorZ_Score(Preprocesamiento):
    def __init__(self) -> None:
        self.medias: List[float] = []
        self.desviaciones: List[float] = []

    def ajustar(self, dataset: DataSet) -> None:
        self.medias, self.desviaciones = dataset.calcular_medias_desviaciones()

    def transformar_registro(self, registro: Registro) -> Registro:
        if not self.medias or not self.desviaciones:
            raise ValueError("Debes llamar a 'ajustar' antes de transformar.")
        return registro.estandarizar(self.medias, self.desviaciones)

    def transformar_dataSet(self, dataset: DataSet) -> DataSet:
        if not self.medias or not self.desviaciones:
            raise ValueError("Debes llamar a 'ajustar' antes de transformar.")

        registros_estandarizados = []
        for registro in dataset.registros:
            registros_estandarizados.append(self.transformar_registro(registro))
            
        return dataset.crear_subconjunto(registros_estandarizados)



# =====================================================================
# NUEVA CLASE ETAPA 10 (Punto 12)
# =====================================================================
class EliminadorAtributosConstantes(Preprocesamiento):
    """
    Técnica de selección de características (Feature Selection).
    Analiza y elimina atributos que tienen el mismo valor en todos los casos (varianza 0), 
    ya que no aportan información útil al modelo.
    """
    def __init__(self) -> None:
        self.indices_a_eliminar: List[int] = []

    def ajustar(self, dataset: DataSet) -> None:
        if not dataset.registros: return
        num_atributos = len(dataset.registros[0].atributos)
        
        # Si el mínimo y máximo de una columna es el mismo, el valor es constante
        minimos, maximos = dataset.calcular_min_max()
        self.indices_a_eliminar = [i for i in range(num_atributos) if minimos[i] == maximos[i]]

    def transformar_registro(self, registro: Registro) -> Registro:
        if not hasattr(self, 'indices_a_eliminar'):
            raise ValueError("Debes llamar a 'ajustar' antes de transformar.")
            
        # Nos quedamos solo con los atributos "buenos"
        nuevos_attrs = [val for i, val in enumerate(registro.atributos) if i not in self.indices_a_eliminar]
        
        if hasattr(registro, 'objetivo'):
            return registro.__class__(nuevos_attrs, registro.objetivo)
        return registro.__class__(nuevos_attrs)

    def transformar_dataSet(self, dataset: DataSet) -> DataSet:
        if not hasattr(self, 'indices_a_eliminar'):
            raise ValueError("Debes llamar a 'ajustar' antes de transformar.")
            
        # Reutilizamos el nuevo método de la Etapa 10 que programamos en DataSet
        return dataset.eliminar_atributos(self.indices_a_eliminar)