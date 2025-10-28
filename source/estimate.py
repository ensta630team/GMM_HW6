import statsmodels.api as sm
import pandas as pd
import numpy as np 

from statsmodels.tsa.filters.hp_filter import hpfilter

def extract_hp_components(deseasonalized_series, lamb=14400):
    """
    Aplica el filtro HP a una serie (presumiblemente desestacionalizada).
    Devuelve la brecha (componente cíclico) y la tendencia (producto potencial).
    """
    series_clean = deseasonalized_series.dropna()
    cycle, trend = hpfilter(series_clean, lamb=lamb)
    output_gap = cycle.rename('hp_cycle')
    hp_trend = trend.rename('hp_trend')
    return output_gap, hp_trend

def calculate_inflation(df, clean=True):
    """
    Calcula la inflación interanual como el cambio porcentual
    de 12 meses del IPC.
    """
    df_out = df.copy()
    df_out['inflacion'] = df_out['IPC'].pct_change(12) * 100
    if clean:
        return df_out.dropna()
    else:
        return df_out

def deseasonalize_series(raw_series):
    """
    Desestacionaliza una serie usando dummies mensuales.
    Devuelve la serie desestacionalizada (residuos).
    """
    y = pd.to_numeric(raw_series, errors='coerce')
    meses = y.index.month
    mes_dummies = pd.get_dummies(meses, prefix='mes', drop_first=True).astype(float)
    mes_dummies.index = y.index
    X = sm.add_constant(mes_dummies).astype(float)
    
    mask = ~y.isna()
    y_clean = y[mask]
    X_clean = X[mask]
    
    model = sm.OLS(y_clean, X_clean).fit()
    
    deseasonalized = pd.Series(np.nan, index=y.index, name='deseasonalized')
    deseasonalized[mask] = model.resid

    seasonal = pd.Series(np.nan, index=y.index, name='seasonal_component')
    seasonal[mask] = model.fittedvalues

    return deseasonalized, seasonal

def ar_design_matrix(series, lag):
    """
    Construye matriz de diseño X con 'lag' rezagos para un AR(lag).
    """
    # Convertir a pd.Series si es necesario y asegurar que tiene índice de tiempo
    series = pd.Series(series) 
    
    # y: serie original con rezagos removidos
    y = series.iloc[lag:]
    
    # X: concatenar los rezagos
    X = pd.concat([series.shift(i) for i in range(1, lag+1)], axis=1)
    X.columns = [f'lag{i}' for i in range(1, lag+1)]
    X = X.iloc[lag:]
    
    # Añadir constante y limpiar NaNs (por los rezagos)
    X = sm.add_constant(X)
    
    # Asegurar que X e y estén alineados y sin NaNs
    combined = pd.concat([y, X], axis=1).dropna()
    y_clean = combined.iloc[:, 0]
    X_clean = combined.iloc[:, 1:]

    return y_clean, X_clean

def estimate_ar(serie, maxlag=12):
    """
    Estima modelos AR(k) hasta maxlag, calcula los criterios AIC, BIC y HQIC
    manualmente y selecciona el mejor modelo basado en el BIC.
    """
    
    results_list = []
    best_bic = np.inf
    best_lag = 0
    
    for k in range(1, maxlag + 1):
        try:
            y, X = ar_design_matrix(serie, k)
            model = sm.OLS(y, X).fit()
            
            # --- CÁLCULO MANUAL DE CRITERIOS ---
            log_likelihood = model.llf
            n = model.nobs
            num_params = model.df_model + 1 # k incluye la constante
            
            # HQIC = -2*LLF + 2*k*log(log(n))
            hqic_value = -2 * log_likelihood + 2 * num_params * np.log(np.log(n))
            
            current_bic = model.bic 
            
            # Guardar resultados
            results_list.append({
                'Lag': k,
                'AIC': model.aic,
                'BIC': current_bic,
                'HQIC': hqic_value
            })
            
            # 4. Actualizar el mejor lag (basado en BIC)
            if current_bic < best_bic:
                best_bic = current_bic
                best_lag = k
                
        except Exception:
            # Capturar errores de Singular Matrix y continuar
            continue 

    # 5. Generar DataFrame de Criterios
    df_criterios = pd.DataFrame(results_list).set_index('Lag')
    
    if best_lag == 0:
        raise ValueError("No se pudo estimar ningún modelo AR en el rango especificado.")

    # 6. Estimar el modelo final con el mejor lag
    y_final, X_final = ar_design_matrix(serie, best_lag)
    model_final = sm.OLS(y_final, X_final).fit()
    
    print(f"El número óptimo de rezagos (k) según el criterio BIC es: AR({best_lag})")
    
    return model_final, best_lag, df_criterios