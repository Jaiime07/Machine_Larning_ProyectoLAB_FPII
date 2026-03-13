import math
from typing import List, Optional, Union




class Registro:
    """
    Clase Padre: Representa un caso como un punto en un espacio n-dimensional.
    " La ficha del paciente "
    """
    def __init__(self, atributos: List[float]) -> None:
        self.atributos: List[float] = atributos

    def __repr__(self) -> str:
        return f"Registro({self.atributos})"


    # -------------------------------------------------------------
    #                          DISTANCIAS
    # -------------------------------------------------------------


    def distancia_euclidea(self, otro_registro: 'Registro') -> float:
        if len(self.atributos) != len(otro_registro.atributos):
            raise ValueError("Los registros deben tener la misma dimensión.")
        suma_cuadrados = sum((p - q) ** 2 for p, q in zip(self.atributos, otro_registro.atributos))
        return math.sqrt(suma_cuadrados)

    def distancia_manhattan(self, otro_registro: 'Registro') -> float:
        if len(self.atributos) != len(otro_registro.atributos):
            raise ValueError("Los registros deben tener la misma dimensión.")
        suma_absolutos = sum(abs(p - q) for p, q in zip(self.atributos, otro_registro.atributos))
        return float(suma_absolutos)

    def distancia_ponderada(self, otro_registro: 'Registro', pesos: List[float]) -> float:
        if len(self.atributos) != len(otro_registro.atributos) or len(self.atributos) != len(pesos):
            raise ValueError("Las dimensiones de los registros y los pesos deben coincidir.")
        suma_ponderada = sum(
            w * ((p - q) ** 2) for p, q, w in zip(self.atributos, otro_registro.atributos, pesos)
        )
        return math.sqrt(suma_ponderada)

    def calcula_distancia(self, otro_registro: 'Registro', tipo: str = "euclídea", pesos: Optional[List[float]] = None) -> float:
        tipo = tipo.lower()
        if tipo == "euclídea":
            return self.distancia_euclidea(otro_registro)
        elif tipo == "manhattan":
            return self.distancia_manhattan(otro_registro)
        elif tipo == "ponderada":
            if pesos is None:
                raise ValueError("Se necesita una lista de pesos para usar la distancia ponderada.")
            return self.distancia_ponderada(otro_registro, pesos)
        else:
            raise ValueError(f"Tipo de distancia '{tipo}' no válido.")



    def normalizar(self, minimos: List[float], maximos: List[float]) -> 'Registro':
        '''
        Convierte todos los valores a una escala neutra, entre 0 y 1
        '''

        if len(self.atributos) != len(minimos) or len(self.atributos) != len(maximos):
            raise ValueError("Las listas de mínimos y máximos deben tener la misma longitud que los atributos.")
        
        atributos_normalizados = []
        for x, min_val, max_val in zip(self.atributos, minimos, maximos):
            if max_val == min_val:
                atributos_normalizados.append(0.0)
            else:
                x_prima = (x - min_val) / (max_val - min_val)
                atributos_normalizados.append(x_prima)
                
        # TRUCO DE LA ETAPA 2: Retornar dinámicamente el mismo tipo de clase
        # Si la clase hija tiene el atributo 'objetivo', lo pasamos al constructor.
        if hasattr(self, 'objetivo'):
            return self.__class__(atributos_normalizados, self.objetivo)
        else:
            return self.__class__(atributos_normalizados)




    # Función etapa 6: preprocesamiento
    def estandarizar(self, medias: List[float], desviaciones: List[float]) -> 'Registro':
        """
        Devuelve un nuevo objeto Registro con sus atributos estandarizados (Z-Score)
        usando las listas de medias y desviaciones dadas.
        """

        if len(self.atributos) != len(medias) or len(self.atributos) != len(desviaciones):
            raise ValueError("Las listas de medias y desviaciones deben coincidir con la dimensión del registro.")
        
        atributos_estandarizados = []
        for x, media, desv in zip(self.atributos, medias, desviaciones):
            # Prevenir división por cero si todos los valores de un atributo son idénticos
            if desv == 0.0:
                atributos_estandarizados.append(0.0)
            else:
                # Fórmula Z-Score: (valor - media) / desviacion_tipica
                z = (x - media) / desv
                atributos_estandarizados.append(z)
                
        # Reutilizamos el truco dinámico para devolver la clase hija correcta
        if hasattr(self, 'objetivo'):
            return self.__class__(atributos_estandarizados, self.objetivo)
        else:
            return self.__class__(atributos_estandarizados)
        
        
        
    def k_vecinos(self, registros: List['Registro'], k: int, distancia: str = "euclídea", pesos: Optional[List[float]] = None) -> List[int]:
        distancias_con_indices = []
        for i, registro in enumerate(registros):
            distancia_actual = self.calcula_distancia(registro, distancia, pesos)
            distancias_con_indices.append((distancia_actual, i))
            
        distancias_con_indices.sort()
        
        indices_cercanos = []
        for distancia, indice in distancias_con_indices[:k]:
            indices_cercanos.append(indice)
            
        return indices_cercanos


# =====================================================================
# ETAPA 2: NUEVAS CLASES HIJAS
# =====================================================================

class RegistroClasificacion(Registro):
    """
    Hija de Registro. Usada cuando la etiqueta es discreta (ej: 'Leve', 'Grave').
    """
    def __init__(self, atributos: List[float], objetivo: str) -> None:
        # Llamamos al constructor del padre (Registro) con super() para que guarde los atributos
        super().__init__(atributos)
        # Añadimos el nuevo dato específico de esta clase hija
        self.objetivo: str = objetivo

    def __repr__(self) -> str:
        # Redefinimos cómo se imprime para mostrar también el objetivo
        return f"RegistroClasificacion(atributos={self.atributos}, objetivo='{self.objetivo}')"


class RegistroRegresion(Registro):
    """
    Hija de Registro. Usada cuando la etiqueta es un valor real (ej: 1500.50 €).
    """
    def __init__(self, atributos: List[float], objetivo: float) -> None:
        super().__init__(atributos)
        self.objetivo: float = objetivo

    def __repr__(self) -> str:
        return f"RegistroRegresion(atributos={self.atributos}, objetivo={self.objetivo})"
