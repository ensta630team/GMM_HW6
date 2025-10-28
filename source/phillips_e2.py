import statsmodels.api as sm
import pandas as pd
import numpy as np
import sys
import os

from statsmodels.tsa.ar_model import ar_select_order
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import breaks_cusumolsresid


def _prepare_data_enfoque2(data):
    """
    Paso 1: Prepara las variables de inflación (ciclo) y PIB (ciclo).
    (VERSIÓN CORREGIDA PARA MANEJAR NaNs)
    """
    print("--- (Paso 1) Preparando Datos ---")
    data["Inflacion"] = (data["IPC"] - data["IPC"].shift(1))/data["IPC"].shift(1)
    
    imacec_limpio_serie = data["IMACEC"].dropna()
    ciclo_imacec, _ = sm.tsa.filters.hpfilter(imacec_limpio_serie, lamb = 1296000)

    inflacion_limpia_serie = data["Inflacion"].dropna()
    ciclo_inflacion, _ = sm.tsa.filters.hpfilter(inflacion_limpia_serie, lamb = 1296000)

    data["Ciclo_IMACEC"] = ciclo_imacec
    data["Ciclo_Inflacion"] = ciclo_inflacion
    
    print("Datos procesados (primeras filas con NaNs de alineación):")
    print(data.head(5))
    
    # Extraer para trabajar
    inflacion_lista = (data["Ciclo_Inflacion"]).tolist()
    # sacar primera observacion (NaN por cálculo de inflación)
    inflacion_lista = inflacion_lista[1:] 
    
    pib_lista = (data["Ciclo_IMACEC"]).tolist()
    # sacar primera observacion (para alinear con inflación)
    pib_lista = pib_lista[1:] 
    
    df_listas = pd.DataFrame({
        'inflacion': inflacion_lista,
        'pib': pib_lista
    }).dropna()

    # Devolvemos las listas limpias y alineadas
    inflacion_limpia_lista = df_listas['inflacion'].tolist()
    pib_limpio_lista = df_listas['pib'].tolist()

    inflacion_final = inflacion_limpia_lista[::-1] 
    pib_final = pib_limpio_lista[::-1]
    
    print(f"Listas limpias preparadas. Tamaño Inflación: {len(inflacion_final)}, Tamaño PIB: {len(pib_final)}")
    
    return inflacion_final, pib_final, data # Retornar data actualizada también


def _estimate_long_models(inflacion_ciclo, pib_ciclo):
    """
    Paso 2: Estimar modelos "largos" por BIC y HQIC.
    """
    print("\n--- (Paso 2) Estimando Modelos Largos (BIC/HQIC) ---")
    
    # Calculo de rezagos BIC
    print("Estimando modelo BIC...")
    rezagos_bic = ar_select_order(inflacion_ciclo, maxlag=20, ic="bic", exog = pib_ciclo)
    modelo_bic = AutoReg(inflacion_ciclo, lags=rezagos_bic.ar_lags, exog = pib_ciclo).fit()
    print("---------------------------------------------------------")
    print("-------------------------- BIC --------------------------")
    print("---------------------------------------------------------")
    print(modelo_bic.summary())
    
    # Calculo de rezagos HQIC
    print("Estimando modelo HQIC...")
    rezagos_hqic = ar_select_order(inflacion_ciclo, maxlag=20, ic="hqic", exog = pib_ciclo)
    modelo_hqic = AutoReg(inflacion_ciclo, lags=rezagos_hqic.ar_lags, exog = pib_ciclo).fit()
    print("--------------------------------------------------------")
    print("------------------------- HQIC -------------------------")
    print("--------------------------------------------------------")
    print(modelo_hqic.summary())
    
    return modelo_bic, modelo_hqic

def _estimate_final_model(inflacion_ciclo, pib_ciclo, adelantos):
    """
    Paso 3: Estimar modelo Final (usando ciclos).
    """
    print("\n--- (Paso 3) Estimando Modelo Final (Ciclos) ---")
    matriz = pd.DataFrame({"Inflacion": inflacion_ciclo})
    matriz["Constante"] = np.ones(len(inflacion_ciclo))
    
    for x in adelantos:
        matriz[f"adelanto_{x}"] = matriz["Inflacion"].shift(x)
    
    matriz["Brecha Pib"] = pib_ciclo
    matriz = matriz.dropna()
    
    X = matriz[["Constante"]+["adelanto_1"]+["adelanto_6"]+["adelanto_13"]+["Brecha Pib"]]
    Y = matriz["Inflacion"]
    
    modelo = OLS(Y,X).fit()
    print(modelo.summary())
    return modelo

def _estimate_model_raw_inflation(data, pib_ciclo_list, adelantos):
    """
    Paso 4: Estimar modelo con inflación bruta (no ciclo) y calcular MSE.
    """
    print("\n--- (Paso 4) Estimando Modelo (Inflación Bruta) y MSE ---")
    
    inflacion_bruta = (data["Inflacion"]).tolist()
    inflacion_bruta = inflacion_bruta[1:] # Sacar NaN
    inflacion_bruta = inflacion_bruta[::-1] # Revertir
        
    pib_ciclo_proc = data["Ciclo_IMACEC"].tolist()
    pib_ciclo_proc = pib_ciclo_proc[1:] # Alinear con inflación bruta
    pib_ciclo_proc = pib_ciclo_proc[::-1] # Revertir

    matriz = pd.DataFrame({
        "Inflacion": inflacion_bruta,
        "Brecha Pib": pib_ciclo_proc
    })
    
    matriz["Constante"] = np.ones(len(matriz))
    
    for x in adelantos:
        matriz[f"adelanto_{x}"] = matriz["Inflacion"].shift(x)
    
    matriz = matriz.dropna()
    
    X = matriz[["Constante"]+["adelanto_1"]+["adelanto_6"]+["adelanto_13"]+["Brecha Pib"]]
    Y = matriz["Inflacion"]
    
    modelo_raw = OLS(Y,X).fit()
    
    # Calcular mse
    MSE = (modelo_raw.resid ** 2).mean()
    print("\nEl error cuadratico medio de los resiudos es: ", MSE)
    
    return modelo_raw, MSE

def _run_stability_test(modelo_raw):
    """
    Paso 6: Test de Estabilidad CUMSUM.
    """
    print("\n--- (Paso 6) Test de Estabilidad CUMSUM ---")
    
    residuos_ordenados = modelo_raw.resid.values[::-1]
    e2_cumsum = breaks_cusumolsresid(residuos_ordenados, ddof=modelo_raw.df_model)
    
    print("Resultados Test CUMSUM (estadistico, p-valor, (crit 1%, 5%, 10%)): ")
    print(e2_cumsum)
    return e2_cumsum

# --- Función Principal ---
def phillips_enfoque2(data):
    """
    Ejecuta el pipeline completo del Enfoque 2 de la curva de Phillips.
    
    Argumentos:
    data (pd.DataFrame): DataFrame debe contener columnas "IPC" e "IMACEC".
    """
    
    inflacion_ciclo_limpia, pib_ciclo_limpio, data_proc = _prepare_data_enfoque2(data.copy())

    _estimate_long_models(inflacion_ciclo_limpia, pib_ciclo_limpio)
    
    adelantos = [1, 6, 13]
    _estimate_final_model(inflacion_ciclo_limpia, pib_ciclo_limpio, adelantos)

    modelo_raw, mse = _estimate_model_raw_inflation(data_proc, pib_ciclo_limpio, adelantos)
        
    _run_stability_test(modelo_raw)
    
    print("\n--- Pipeline Enfoque 2 Completado ---")
    return modelo_raw, mse