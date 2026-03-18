from abc import ABC, abstractmethod
from typing import Optional, List
from collections import Counter
from dataset import DataSet
from registro import Registro


# La sala de la inteligencia artificial.

class Modelo(ABC):
    """
    Clase abstracta base para cualquier modelo de Machine Learning.
    """
    def __init__(self) -> None:
        self.datos_entrenamiento: Optional[DataSet] = None

    def entrenar(self, dataset: DataSet) -> None:
        self.datos_entrenamiento = dataset

    @abstractmethod
    def predecir(self, registro: Registro):
        pass

# =====================================================================
# CLASES HIJAS: ALGORITMOS PREDICTIVOS
# =====================================================================

class Clasificador_kNN(Modelo):
    """
    Modelo de clasificación basado en los k-vecinos más cercanos.
    """
    def __init__(self, k: int, distancia: str = "euclídea", pesos: Optional[List[float]] = None) -> None:
        super().__init__()
        self.k: int = k
        self.distancia: str = distancia
        self.pesos: Optional[List[float]] = pesos

    def predecir(self, registro: Registro) -> str:
        """
        Predice la etiqueta buscando los k vecinos más cercanos en el dataset 
        de entrenamiento y devolviendo la clase mayoritaria.
        """
        # 1. Comprobación de seguridad
        if self.datos_entrenamiento is None or not self.datos_entrenamiento.registros:
            raise ValueError("Error: El modelo debe ser entrenado con un DataSet antes de predecir.")
        
        # 2. Buscar los índices de los vecinos más cercanos
        indices_vecinos = registro.k_vecinos(
            registros=self.datos_entrenamiento.registros,
            k=self.k,
            distancia=self.distancia,
            pesos=self.pesos
        )
        
        # 3. Extraer las etiquetas (objetivos) de esos vecinos específicos
        etiquetas_vecinos = []
        for indice in indices_vecinos:
            vecino = self.datos_entrenamiento.registros[indice]
            # Como es un Clasificador, sabemos que el vecino tiene el atributo 'objetivo'
            etiquetas_vecinos.append(vecino.objetivo)
            
        # 4. Encontrar la etiqueta más común (votación mayoritaria)
        contador = Counter(etiquetas_vecinos)
        # most_common(1) devuelve una lista con una tupla: [('Etiqueta', Votos)]
        etiqueta_ganadora = contador.most_common(1)[0][0]
        
        return etiqueta_ganadora
    


# clases de la etapa 8

import random




class Regresor_kNN(Modelo):
    """
    Modelo de regresión basado en los k-vecinos más cercanos.

    Para clasificar, hacíamos una votación (ej: 2 votos de "Enfermo" vs 1 "Sano"). 
    Pero para regresión (ej: precios de casas),bno se puede votar. Si los 3 vecinos más cercanos
    valen 100€, 120€ y 110€,  el algoritmo simplemente calcula la media aritmética de esos 
    vecinos (110€) y esa es la predicción.
    """
    def __init__(self, k: int, distancia: str = "euclídea", pesos: Optional[List[float]] = None) -> None:
        super().__init__()
        self.k: int = k
        self.distancia: str = distancia
        self.pesos: Optional[List[float]] = pesos

    def predecir(self, registro: Registro) -> float:
        """
        Predice un valor numérico devolviendo la media matemática de los 'k' vecinos.
        """
        if self.datos_entrenamiento is None or not self.datos_entrenamiento.registros:
            raise ValueError("Error: El modelo debe ser entrenado antes de predecir.")
        
        # 1. Buscamos los vecinos igual que en clasificación
        indices_vecinos = registro.k_vecinos(
            registros=self.datos_entrenamiento.registros,
            k=self.k,
            distancia=self.distancia,
            pesos=self.pesos
        )
        
        # 2. Extraemos el 'objetivo' (que ahora son números, no textos)
        valores_vecinos = [self.datos_entrenamiento.registros[i].objetivo for i in indices_vecinos]
        
        # 3. La predicción es la media aritmética de los vecinos
        return sum(valores_vecinos) / len(valores_vecinos)




class Clasificador_centroide(Modelo):
    """
    Clasificador basado en la distancia al centroide (punto medio) de cada clase.

    En lugar de comparar al paciente nuevo con los 500 pacientes del hospital (que gasta mucha memoria),
    este modelo calcula al "Paciente Sano Ideal" y al "Paciente Enfermo Ideal".
    Estos pacientes "ideales" (los centroides) son simplemente la media de todos los atributos de cada 
    grupo. Luego, cuando llega un paciente nuevo, solo calculamos la distancia contra esos dos representantes.
    El que esté más cerca, gana. Es brutalmente rápido.
    """
    def __init__(self, distancia: str = "euclídea") -> None:
        super().__init__()
        self.distancia: str = distancia
        # Diccionario para guardar el centroide de cada etiqueta (ej: {'Sano': Registro(..), 'Enfermo': Registro(..)})
        self.centroides: dict = {}

    def entrenar(self, dataset: DataSet) -> None:
        """
        Agrupa los registros por etiqueta y calcula el registro 'promedio' de cada grupo.
        """
        super().entrenar(dataset)
        
        # 1. Agrupar atributos por etiqueta
        grupos = {}
        for reg in dataset.registros:
            etiqueta = reg.objetivo
            if etiqueta not in grupos:
                grupos[etiqueta] = []
            grupos[etiqueta].append(reg.atributos)
            
        # 2. Calcular el centroide (la media de los atributos) para cada grupo
        self.centroides = {}
        for etiqueta, lista_atributos in grupos.items():
            num_atributos = len(lista_atributos[0])
            total_registros = len(lista_atributos)
            
            suma_atributos = [0.0] * num_atributos
            for atributos in lista_atributos:
                for i in range(num_atributos):
                    suma_atributos[i] += atributos[i]
                    
            # Obtenemos el punto central
            atributos_centroide = [suma / total_registros for suma in suma_atributos]
            
            # Guardamos un "Registro falso" sin etiqueta para poder usar sus funciones de calcular_distancia
            self.centroides[etiqueta] = Registro(atributos_centroide)

    def predecir(self, registro: Registro) -> str:
        """
        Asigna la etiqueta del centroide más cercano.
        """
        if not self.centroides:
            raise ValueError("Error: El modelo debe ser entrenado antes de predecir.")
            
        mejor_distancia = float('inf')
        etiqueta_ganadora = None
        
        for etiqueta, centroide in self.centroides.items():
            dist = registro.calcula_distancia(centroide, self.distancia)
            if dist < mejor_distancia:
                mejor_distancia = dist
                etiqueta_ganadora = etiqueta
                
        return etiqueta_ganadora



class Regresor_lineal_multiple(Modelo):
    """
    Aproximación heurística (Gradiente Descendente) para calcular una recta de regresión.
    """
    def __init__(self, learning_rate: float = 0.01, epochs: int = 1000) -> None:
        super().__init__()
        # Hiperparámetros de la heurística
        self.learning_rate = learning_rate
        self.epochs = epochs
        # Los pesos de la ecuación de la recta
        self.coeficientes: List[float] = []
        self.interseccion: float = 0.0

    
    def entrenar(self, dataset: DataSet) -> None:
        super().entrenar(dataset)
        num_atributos = len(dataset.registros[0].atributos)
        self.coeficientes = [random.uniform(-1.0, 1.0) for _ in range(num_atributos)]
        self.interseccion = random.uniform(-1.0, 1.0)
        
        # EARLY STOPPING
        error_anterior = float('inf')
        tolerancia = 0.0001 # Si el error cambia menos que esto, paramos
        
        for epoca in range(self.epochs):
            error_total_epoca = 0.0
            for reg in dataset.registros:
                y_pred = self.interseccion + sum(c * x for c, x in zip(self.coeficientes, reg.atributos))
                error = y_pred - reg.objetivo
                error_total_epoca += abs(error)
                
                self.interseccion -= self.learning_rate * error
                for i in range(num_atributos):
                    self.coeficientes[i] -= self.learning_rate * error * reg.atributos[i]
            
            # Comprobamos si nos hemos estancado
            if abs(error_anterior - error_total_epoca) < tolerancia:
                # ¡Hemos terminado antes de tiempo!
                break 
            error_anterior = error_total_epoca

    def predecir(self, registro: Registro) -> float:
        """
        Aplica la fórmula matemática de la recta aprendida.
        """
        if not self.coeficientes:
            raise ValueError("Error: El modelo debe ser entrenado antes de predecir.")
            
        return self.interseccion + sum(c * x for c, x in zip(self.coeficientes, registro.atributos))
