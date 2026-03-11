from abc import ABC, abstractmethod
from typing import List, Tuple
from registro import Registro, RegistroClasificacion, RegistroRegresion
import math
# dataset es un archivador de todos los registros


class DataSet(ABC):
    """
    Clase contenedora abstracta para conjuntos de datos (Registros).
    """
    def __init__(self) -> None:
        self.registros: List[Registro] = []
        self.nombres_atributos: List[str] = []

    def set_cabeceras(self, cabeceras: List[str]) -> None:
        self.nombres_atributos = cabeceras[:-1]

    @abstractmethod
    def agregar_registro(self, registro: Registro) -> None:
        pass # Implementamos el método en las clases hijas

    

    def calcular_min_max(self) -> Tuple[List[float], List[float]]:
        '''
        Entra: [3.4,5.7], [2.7,7.3] y [4.5,6.4]. Devuelve [2.7 (mínimo de los valores 0), 5.7 (mínimo de los valores 1] 
        y [4,5, 7.3] (máximos de los valores 0 y 1 respectivamente).
        '''

        if not self.registros:
            return [], []
            
        num_atributos = len(self.registros[0].atributos)
        minimos = [float('inf')] * num_atributos  #llena las listas del númreo de infinitos que marque num_atributos, al comparar cualquier valor será menos que infinito
        maximos = [float('-inf')] * num_atributos

        for registro in self.registros:
            for i, valor in enumerate(registro.atributos):
                if valor < minimos[i]:
                    minimos[i] = valor
                if valor > maximos[i]:
                    maximos[i] = valor
                    
        return minimos, maximos

    def crear_subconjunto(self, lista_registros: List[Registro]) -> 'DataSet': # le pasasmos una lista de atributos para crear un nuevo subconjunto con ella
        nuevo_dataset = self.__class__()
        nuevo_dataset.registros = lista_registros
        nuevo_dataset.nombres_atributos = self.nombres_atributos.copy() 
        return nuevo_dataset

    # Función pedida en la etapa 6: preprocesamiento
    def calcular_medias_desviaciones(self) -> Tuple[List[float], List[float]]:
        """
        Devuelve dos listas: una con las medias y otra con las desviaciones 
        típicas poblacionales para cada columna (atributo).
        """
        if not self.registros:
            return [], []
            
        num_atributos = len(self.registros[0].atributos)
        n = len(self.registros) # Número total de pacientes
        
        # 1. Calcular las Medias
        sumas = [0.0] * num_atributos
        for registro in self.registros:
            for i, valor in enumerate(registro.atributos):
                sumas[i] += valor
                
        # Media = suma total / cantidad de elementos
        medias = [suma / n for suma in sumas]
        
        # 2. Calcular las Desviaciones Típicas (Varianza -> Raíz Cuadrada)
        sumas_cuadrados_dif = [0.0] * num_atributos
        for registro in self.registros:
            for i, valor in enumerate(registro.atributos):
                # Sumatorio de (x - media)^2
                sumas_cuadrados_dif[i] += (valor - medias[i]) ** 2
                
        # Desviación Típica = raíz cuadrada de (suma_diferencias / n)
        desviaciones = [math.sqrt(suma_dif / n) for suma_dif in sumas_cuadrados_dif]
        
        return medias, desviaciones
    

    
# =====================================================================
# CLASES HIJAS DE DATASET
# =====================================================================

class DataSetClasificacion(DataSet):
    """
    Contenedor exclusivo para problemas de clasificación (etiquetas de texto).
    """
    def agregar_registro(self, registro: Registro) -> None:
        # Verificamos que el registro sea estrictamente de Clasificación
        if isinstance(registro, RegistroClasificacion):
            self.registros.append(registro)
        else:
            # Si intentan meter un registro normal o de regresión, lanzamos error
            raise TypeError("Error: Solo se pueden añadir objetos de tipo RegistroClasificacion a este DataSet.")


class DataSetRegresion(DataSet):
    """
    Contenedor exclusivo para problemas de regresión (etiquetas numéricas).
    """
    def agregar_registro(self, registro: Registro) -> None:
        # Verificamos que el registro sea estrictamente de Regresión
        if isinstance(registro, RegistroRegresion):
            self.registros.append(registro)
        else:
            # Si intentan meter otro tipo, lanzamos error
            raise TypeError("Error: Solo se pueden añadir objetos de tipo RegistroRegresion a este DataSet.")