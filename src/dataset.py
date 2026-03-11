import math
from abc import ABC, abstractmethod
from typing import List, Tuple
from registro import Registro, RegistroClasificacion, RegistroRegresion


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
        pass 

    def calcular_min_max(self) -> Tuple[List[float], List[float]]:
        if not self.registros:
            return [], []
            
        num_atributos = len(self.registros[0].atributos)
        minimos = [float('inf')] * num_atributos  
        maximos = [float('-inf')] * num_atributos

        for registro in self.registros:
            for i, valor in enumerate(registro.atributos):
                if valor < minimos[i]:
                    minimos[i] = valor
                if valor > maximos[i]:
                    maximos[i] = valor
                    
        return minimos, maximos

    def crear_subconjunto(self, lista_registros: List[Registro]) -> 'DataSet': 
        nuevo_dataset = self.__class__()
        nuevo_dataset.registros = lista_registros
        nuevo_dataset.nombres_atributos = self.nombres_atributos.copy() 
        return nuevo_dataset

    def calcular_medias_desviaciones(self) -> Tuple[List[float], List[float]]:
        if not self.registros:
            return [], []
            
        num_atributos = len(self.registros[0].atributos)
        n = len(self.registros) 
        
        sumas = [0.0] * num_atributos
        for registro in self.registros:
            for i, valor in enumerate(registro.atributos):
                sumas[i] += valor
                
        medias = [suma / n for suma in sumas]
        
        sumas_cuadrados_dif = [0.0] * num_atributos
        for registro in self.registros:
            for i, valor in enumerate(registro.atributos):
                sumas_cuadrados_dif[i] += (valor - medias[i]) ** 2
                
        desviaciones = [math.sqrt(suma_dif / n) for suma_dif in sumas_cuadrados_dif]
        
        return medias, desviaciones


    # ==========================================
    # NUEVO MÉTODO ETAPA 10
    # ==========================================

    def eliminar_atributos(self, indices_a_eliminar: List[int]) -> 'DataSet':
        """
        Devuelve un nuevo DataSet eliminando las columnas (atributos) pasadas en la lista de índices.

        Para no romper el programa y respetar la inmutabilidad, esta función construye copias frescas 
        de los registros excluyendo las columnas seleccionadas y devolviendo un DataSet completamente nuevo
        """
        
        if not self.registros:
            return self
            
        num_atributos = len(self.registros[0].atributos)
        
        # 1. Comprobar que los índices están en un rango lógico
        for idx in indices_a_eliminar:
            if idx < 0 or idx >= num_atributos:
                raise ValueError(f"Error: El índice {idx} está fuera del rango lógico (0 a {num_atributos-1}).")

        # 2. Averiguar qué índices nos quedamos
        indices_mantener = [i for i in range(num_atributos) if i not in indices_a_eliminar]

        # 3. Crear el nuevo dataset
        nuevo_dataset = self.__class__()
        
        # Actualizar nombres de atributos si existen
        if self.nombres_atributos:
            nuevo_dataset.nombres_atributos = [self.nombres_atributos[i] for i in indices_mantener]

        # 4. Crear los nuevos registros recortados
        nuevos_registros = []
        for reg in self.registros:
            nuevos_attrs = [reg.atributos[i] for i in indices_mantener]
            
            # Reinstanciamos dinámicamente manteniendo la clase hija correcta
            if hasattr(reg, 'objetivo'):
                nuevo_reg = reg.__class__(nuevos_attrs, reg.objetivo)
            else:
                nuevo_reg = reg.__class__(nuevos_attrs)
                
            nuevos_registros.append(nuevo_reg)
            
        nuevo_dataset.registros = nuevos_registros
        return nuevo_dataset
        
# =====================================================================
# CLASES HIJAS DE DATASET
# =====================================================================

class DataSetClasificacion(DataSet):
    def agregar_registro(self, registro: Registro) -> None:
        if isinstance(registro, RegistroClasificacion):
            self.registros.append(registro)
        else:
            raise TypeError("Error: Solo se pueden añadir objetos de tipo RegistroClasificacion a este DataSet.")

class DataSetRegresion(DataSet):
    def agregar_registro(self, registro: Registro) -> None:
        if isinstance(registro, RegistroRegresion):
            self.registros.append(registro)
        else:
            raise TypeError("Error: Solo se pueden añadir objetos de tipo RegistroRegresion a este DataSet.")