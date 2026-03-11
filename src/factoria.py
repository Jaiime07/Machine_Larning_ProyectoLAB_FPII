import csv
from typing import List
# Importamos las clases necesarias de nuestros otros módulos
from registro import RegistroClasificacion, RegistroRegresion
from dataset import DataSetClasificacion, DataSetRegresion

class FactoriaCSV:
    """
    Fábrica encargada de leer ficheros CSV y construir DataSets completos.
    """
    
    # @staticmethod significa que no necesitamos crear un objeto FactoriaCSV 
    # para usar esta función. Podemos llamarla directamente.
    @staticmethod
    def crear_dataset_clasificacion(ruta_fichero: str, indice_objetivo: int = -1) -> DataSetClasificacion:
        dataset = DataSetClasificacion()
        
        with open(ruta_fichero, mode='r', encoding='utf-8') as archivo:
            lector = csv.reader(archivo)
            
            # 1. Extraer la primera fila (Cabeceras)
            fila_cabeceras = next(lector)
            # Reordenamos para que el objetivo quede al final (para que set_cabeceras funcione bien)
            nombre_objetivo = fila_cabeceras.pop(indice_objetivo)
            fila_cabeceras.append(nombre_objetivo)
            dataset.set_cabeceras(fila_cabeceras)
            
            # 2. Leer los datos fila por fila
            for fila in lector:
                if not fila: continue # Saltamos líneas en blanco si las hay
                
                # Extraemos la etiqueta (texto) en la posición indicada
                etiqueta = fila.pop(indice_objetivo)
                # El resto de la fila son los atributos numéricos
                atributos = [float(x) for x in fila]
                
                # Creamos el registro y lo añadimos
                registro = RegistroClasificacion(atributos, etiqueta)
                dataset.agregar_registro(registro)
                
        return dataset

    @staticmethod
    def crear_dataset_regresion(ruta_fichero: str, indice_objetivo: int = -1) -> DataSetRegresion:
        dataset = DataSetRegresion()
        
        with open(ruta_fichero, mode='r', encoding='utf-8') as archivo:
            lector = csv.reader(archivo)
            
            fila_cabeceras = next(lector)
            nombre_objetivo = fila_cabeceras.pop(indice_objetivo)
            fila_cabeceras.append(nombre_objetivo)
            dataset.set_cabeceras(fila_cabeceras)
            
            for fila in lector:
                if not fila: continue
                
                # En regresión, el objetivo TIENE que ser un número (float)
                objetivo_num = float(fila.pop(indice_objetivo))
                atributos = [float(x) for x in fila]
                
                registro = RegistroRegresion(atributos, objetivo_num)
                dataset.agregar_registro(registro)
                
        return dataset


# Importamos openpyxl solo si vamos a usar Excel
try:
    import openpyxl
except ImportError:
    openpyxl = None

class FactoriaXLS:
    """
    Fábrica encargada de leer ficheros Excel (.xlsx) y construir DataSets.
    """
    
    @staticmethod
    def crear_dataset_clasificacion(ruta_fichero: str, indice_objetivo: int = -1) -> DataSetClasificacion:
        if openpyxl is None:
            raise ImportError("Necesitas instalar 'openpyxl' para leer archivos Excel (pip install openpyxl).")
            
        dataset = DataSetClasificacion()
        wb = openpyxl.load_workbook(ruta_fichero)
        hoja = wb.active # Cogemos la primera pestaña del Excel
        
        # Leemos todas las filas del Excel
        filas = list(hoja.values)
        
        # Fila 0 son cabeceras
        fila_cabeceras = list(filas[0])
        nombre_objetivo = fila_cabeceras.pop(indice_objetivo)
        fila_cabeceras.append(nombre_objetivo)
        dataset.set_cabeceras(fila_cabeceras)
        
        # Resto de filas
        for fila in filas[1:]:
            fila_lista = list(fila)
            etiqueta = str(fila_lista.pop(indice_objetivo))
            atributos = [float(x) for x in fila_lista]
            
            registro = RegistroClasificacion(atributos, etiqueta)
            dataset.agregar_registro(registro)
            
        return dataset

    @staticmethod
    def crear_dataset_regresion(ruta_fichero: str, indice_objetivo: int = -1) -> DataSetRegresion:
        if openpyxl is None:
            raise ImportError("Necesitas instalar 'openpyxl' para leer archivos Excel.")
            
        dataset = DataSetRegresion()
        wb = openpyxl.load_workbook(ruta_fichero)
        hoja = wb.active
        
        filas = list(hoja.values)
        
        fila_cabeceras = list(filas[0])
        nombre_objetivo = fila_cabeceras.pop(indice_objetivo)
        fila_cabeceras.append(nombre_objetivo)
        dataset.set_cabeceras(fila_cabeceras)
        
        for fila in filas[1:]:
            fila_lista = list(fila)
            objetivo_num = float(fila_lista.pop(indice_objetivo))
            atributos = [float(x) for x in fila_lista]
            
            registro = RegistroRegresion(atributos, objetivo_num)
            dataset.agregar_registro(registro)
            
        return dataset