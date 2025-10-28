#%%writefile /content/EnglishEconometricsPipeline-main/source/phillips_enfoque2.py
import os
import matplotlib as mpl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import statsmodels.api as sm
from statsmodels.tsa.ar_model import ar_select_order
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import breaks_cusumolsresid

def phillips_enfoque2(data):
  ######################### Paso 1: Crear las variables #######################
  # Creo variable inflación
  data["Inflacion"] = (data["IPC"] - data["IPC"].shift(1))/data["IPC"].shift(1)
  # saco el ciclo a la inflación y al producto
  ciclo_imacec, _ = sm.tsa.filters.hpfilter(data["IMACEC"], lamb = 1296000)
  ciclo_inflacion, _ = sm.tsa.filters.hpfilter(data["Inflacion"], lamb = 1296000)
  # las agrego al df
  data["Ciclo_IMACEC"] = ciclo_imacec
  # tener en cuenta que falta una observación
  data["Ciclo_Inflacion"] = ciclo_imacec.reindex(data.index)
  # Imprimir tabla para ver como se ven las variables
  print(data)
  # Para trabajar con las variables las voy a extraer
  inflacion = (data["Ciclo_Inflacion"]).tolist()
  # sacar primera observacion, ya que se pierde una al calcular inflacion
  inflacion = inflacion[1:]
  # dar vuelta la serie. Esto es muy importante, ya que se regresionara sobre
  # "adelantos" en vez de "rezagos".
  inflacion = inflacion[::-1]
  # Analogo para el producto
  pib = (data["Ciclo_IMACEC"]).tolist()
  pib = pib[1:]
  pib = pib[::-1]
  # Imprimir para ver como son
  print(inflacion)
  print(pib)

  ############## Paso 2: Estimar modelos "largos" por BIC y HQIC ##############
  # Calculo de rezgaos
  rezagos_bic = ar_select_order(inflacion, maxlag=20, ic="bic", exog = pib)
  # Estimacion
  modelo_bic = AutoReg(inflacion, lags=rezagos_bic.ar_lags, exog = pib).fit()
  # Imprimir resultados
  print("---------------------------------------------------------")
  print("-------------------------- BIC --------------------------")
  print("---------------------------------------------------------")
  print(modelo_bic.summary())
  # Calculo de rezgaos
  rezagos_hqic = ar_select_order(inflacion, maxlag=20, ic="hqic", exog = pib)
  # Estimacion
  modelo_hqic = AutoReg(inflacion, lags=rezagos_hqic.ar_lags, exog = pib).fit()
  # Imprimir resultados
  print("--------------------------------------------------------")
  print("------------------------- HQIC -------------------------")
  print("--------------------------------------------------------")
  print(modelo_hqic.summary())

  ####################### Paso 3: Estimar modelos Final #######################
  adelantos = [1, 6, 13]
  # matriz dataframe
  matriz = pd.DataFrame({"Inflacion": inflacion})
  # Añadir constante
  matriz["Constante"] = np.ones(len(inflacion))
  # Añadir adelantos
  for x in adelantos:
    matriz[f"adelanto_{x}"] = matriz["Inflacion"].shift(x)
  # Añadir brecha pib
  matriz["Brecha Pib"] = pib
  # Eliminar NA por los adelnatos
  matriz = matriz.dropna()
  # Estimar modelo
  X = matriz[["Constante"]+["adelanto_1"]+["adelanto_6"]+["adelanto_13"]+["Brecha Pib"]]
  Y = matriz["Inflacion"]
  modelo = OLS(Y,X).fit()
  # Estimar resultados
  print(modelo.summary())

  #################### Paso 4: Calcular MSE de los resiudos ####################
  # Primero, cambiar variable dependiente a misma del enfoque 1 (bruta,
  # no el ciclo)
  inflacion = (data["Inflacion"]).tolist()
  inflacion = inflacion[1:]
  inflacion = inflacion[::-1]
  # De neuvo, estimar
  adelantos = [1, 6, 13]
  matriz = pd.DataFrame({"Inflacion": inflacion})
  matriz["Constante"] = np.ones(len(inflacion))
  for x in adelantos:
    matriz[f"adelanto_{x}"] = matriz["Inflacion"].shift(x)
  matriz["Brecha Pib"] = pib
  matriz = matriz.dropna()
  X = matriz[["Constante"]+["adelanto_1"]+["adelanto_6"]+["adelanto_13"]+["Brecha Pib"]]
  Y = matriz["Inflacion"]
  modelo = OLS(Y,X).fit()
  # Calcular mse
  MSE = (modelo.resid ** 2).mean()
  print("El error cuadratico medio de los resiudos es: ",MSE)

  ############# Paso 5: Graficar Serie de la Inflación vs Predicha #############
  # Estaban invertidos, por lo que hay que volver a darlos vueltas
  reales = Y.values[::-1]
  predicciones = modelo.fittedvalues.values[::-1]
  # Garficar
  plt.figure(figsize=(6.4,4))
  plt.plot(reales, label="Serie Inflación Real")
  plt.plot(predicciones, label="Serie Inflación Predicha")
  plt.legend()
  plt.title("Serie de Inflación Real y Predicha bajo el Enfoque 2")
  plt.ylabel("Inflación")
  plt.xlabel("Periodos")
  plt.savefig("Phillips_Enfoque2.jpg", format="jpg", dpi=1000)
  plt.show()

  ######################## Paso 6: Test de Estabilidad ########################
  # Test CUMSUM
  e2_cumsum = breaks_cusumolsresid(modelo.resid.values[::-1], ddof=modelo.df_model)
  print("CUMSUM: ", e2_cumsum)
