"""Validación de la RUL frente a la RUL real.

Se usan las predicciones de SOH hechas sobre baterías que el modelo no vio al
entrenar (validación cruzada y test). La RUL se estima en distintos momentos de
la vida de cada batería que llega al fin de vida y se compara con la real.
"""
from pathlib import Path

import pandas as pd

from src.rul import EOL_SOH, MIN_PUNTOS, estimar_rul

PREDICCIONES = Path("results/predictions.csv")
MODELO = "XGBoost"  # el modelo de la vista de usuario
NIVELES = (90.0, 85.0)  # SOH real en el que se hace cada estimación


def cargar_predicciones() -> pd.DataFrame:
    """Lee las predicciones guardadas y se queda con las del modelo elegido."""
    df = pd.read_csv(PREDICCIONES)
    return df[df["modelo"] == MODELO]


def ciclo_fin_de_vida(bateria: pd.DataFrame):
    """Primer ciclo con SOH real por debajo del umbral, o None si nunca llega."""
    por_debajo = bateria[bateria["soh_real"] < EOL_SOH]
    if por_debajo.empty:
        return None
    return int(por_debajo["ciclo"].min())


def evaluar_punto(bateria: pd.DataFrame, k_eol: int, nivel: float):
    """Estima la RUL en el primer ciclo con SOH real por debajo de ``nivel``.

    Usa solo el SOH predicho hasta ese ciclo, como haría la aplicación.
    Devuelve el ciclo, cuántos ciclos de historial había, la RUL real y la
    estimada (None si la aplicación se abstiene), o None si no hay RUL real.
    """
    k = int(bateria[bateria["soh_real"] < nivel]["ciclo"].min())
    rul_real = k_eol - k
    if rul_real <= 0:
        return None
    historial = bateria[bateria["ciclo"] <= k]
    estimacion = estimar_rul(historial["ciclo"], historial["soh_predicho"])
    return {
        "ciclo": k,
        "n_ciclos": len(historial),
        "rul_real": rul_real,
        "rul_estimada": estimacion.ciclos_restantes,
    }


def calcular_resultados() -> pd.DataFrame:
    """Una fila por batería y nivel, con la RUL real y la estimada."""
    filas = []
    for nombre, bateria in cargar_predicciones().groupby("bateria"):
        k_eol = ciclo_fin_de_vida(bateria)
        if k_eol is None:
            continue
        for nivel in NIVELES:
            punto = evaluar_punto(bateria, k_eol, nivel)
            filas.append({"bateria": nombre, "nivel": nivel, **(punto or {})})
    return pd.DataFrame(filas)


def resumir(resultados: pd.DataFrame) -> None:
    """Cuenta los casos de cada tipo y calcula el error de la RUL estimada."""
    for nivel, grupo in resultados.groupby("nivel"):
        sin_punto = grupo["rul_real"].isna().sum()
        poca_historia = (grupo["n_ciclos"] < MIN_PUNTOS).sum()
        sin_tendencia = (grupo["rul_estimada"].isna() & (grupo["n_ciclos"] >= MIN_PUNTOS)).sum()
        evaluadas = grupo[grupo["rul_estimada"].notna()]
        error = evaluadas["rul_estimada"] - evaluadas["rul_real"]
        print(f"SOH real por debajo del {nivel:.0f} %: {len(grupo)} baterías")
        print(f"  sin RUL real (caída brusca): {sin_punto}")
        print(f"  con menos de {MIN_PUNTOS} ciclos de historial: {poca_historia}")
        print(f"  se abstiene por falta de tendencia: {sin_tendencia}")
        print(f"  evaluadas: {len(evaluadas)}")
        print(f"  error medio (estimada - real): {error.mean():.1f} ciclos")
        print(f"  error absoluto medio: {error.abs().mean():.1f} ciclos")
        print(f"  mediana del error absoluto: {error.abs().median():.1f} ciclos")


if __name__ == "__main__":
    resumir(calcular_resultados())