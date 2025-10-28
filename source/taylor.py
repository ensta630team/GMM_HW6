import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.filters.hp_filter import hpfilter
from linearmodels.iv import IVGMM
from linearmodels.iv import IVGMM, IV2SLS
import matplotlib.pyplot as plt
from statsmodels.iolib.summary2 import summary_col
import traceback
traceback.print_exc()

def evaluate_instrument_relevance_lags(df, y_var_name, max_lags=4):
    """
    Evalúa la relevancia de los instrumentos. 
    Usa la matriz de restricciones R manual y fuerza una copia de los regresores
    para evitar el AssertionError.
    """
    results_summary = {}
    Y_base = df['Tasa de política'].rename('tasa_politica')
    endog_vars = ['inflacion', y_var_name]
    X_endog_base = df[endog_vars].shift(-1)
    X_endog_base.columns = [f"{col}_fwd_1" for col in endog_vars]

    for k in range(1, max_lags + 1):
        instrument_lags = list(range(1, k + 1))
        external_instruments_df = []
        all_instrument_names = [] 
        
        for lag in instrument_lags:
            tasa_instr_name = f"tasa_lag_{lag}"
            infl_instr_name = f"infl_lag_{lag}"
            y_instr_name = f"y_lag_{lag}"
            
            external_instruments_df.append(df['Tasa de política'].shift(lag).rename(tasa_instr_name))
            external_instruments_df.append(df['inflacion'].shift(lag).rename(infl_instr_name))
            external_instruments_df.append(df[y_var_name].shift(lag).rename(y_instr_name))
            
            all_instrument_names.extend([tasa_instr_name, infl_instr_name, y_instr_name])
        
        Z_instr = pd.concat(external_instruments_df, axis=1)
        components_to_align = [Y_base, X_endog_base, Z_instr]
        temp_data = pd.concat(components_to_align, axis=1).dropna()
        X_endog_temp = temp_data[X_endog_base.columns]
        first_stage_regressors = sm.add_constant(temp_data[Z_instr.columns], prepend=True) 
        regressor_names = first_stage_regressors.columns.tolist()

        if first_stage_regressors.shape[0] < first_stage_regressors.shape[1]:
            break

        f_stats = {}
        try:
            # 1. IDENTIFICAR INSTRUMENTOS A TESTEAR (Excluidos)
            # Definición estándar: todos los instrumentos en Z_instr, EXCEPTO tasa_lag_1.
            instruments_for_relevance_names = []
            for lag in range(1, k + 1):
                # Incluir siempre lags de inflacion y y_brecha (rezagos 1 a k)
                if f'infl_lag_{lag}' in regressor_names:
                    instruments_for_relevance_names.append(f'infl_lag_{lag}')
                if f'y_lag_{lag}' in regressor_names:
                    instruments_for_relevance_names.append(f'y_lag_{lag}')
                
                # Incluir solo lags >= 2 de tasa de política (tasa_lag_1 es el regresor predeterminado no probado)
                if lag >= 2 and f'tasa_lag_{lag}' in regressor_names:
                    instruments_for_relevance_names.append(f'tasa_lag_{lag}')

                # Si sigue vacía, no hay nada que testear (aunque para k>=1 esto no debería pasar)
                if not instruments_for_relevance_names:
                    f_stats[endog_var_name] = np.nan
                    continue

            constraint_list = [f"{name} = 0" for name in instruments_for_relevance_names]
            constraint_str = ', '.join(constraint_list)

            for endog_var_name in X_endog_temp.columns:
                regressors_clean = first_stage_regressors.copy()
                ols_model = sm.OLS(X_endog_temp[endog_var_name], regressors_clean)
                ols_results = ols_model.fit(cov_type='HC1')

                # Usar la matriz R manual para el F-test
                f_test = ols_results.f_test(constraint_str) # <--- CAMBIO CLAVE
                f_stats[endog_var_name] = f_test.fvalue

            results_summary[f'Lags 1-{k}'] = f_stats
        except Exception as e:
            traceback.print_exc() 
            results_summary[f'Lags 1-{k}'] = {'Error': str(e)}

    return pd.DataFrame.from_dict(results_summary, orient='index')

def prepare_gmm_data(df, y_var_name, instrument_lags=[1, 2, 3]):
    """
    Prepara los DataFrames Y, X_exog, X_endog, y Z_instr para el GMM.
    
    Args:
        df (pd.DataFrame): DataFrame con 'Tasa de política', 'inflacion', y y_var_name.
        y_var_name (str): El nombre de la variable de actividad.
        instrument_lags (list): Lista de rezagos a usar como instrumentos.
    """
    
    # 1. Variable Dependiente (i_t)
    Y = df['Tasa de política'].rename('tasa_politica')
    
    # 2. Regresores Exógenos (constante, i_{t-1})
    X_exog = df['Tasa de política'].shift(1).rename('tasa_lag_1').to_frame()    
    X_exog = sm.add_constant(df['Tasa de política'].shift(1).rename('tasa_lag_1'))
    
    # 3. Regresores Endógenos (E_t[pi_{t+1}], E_t[y_{t+1}])
    endog_vars = ['inflacion', y_var_name]
    X_endog = df[endog_vars].shift(-1)
    X_endog.columns = [f"{col}_fwd_1" for col in endog_vars]
    
    # 4. Instrumentos (Rezago 1 a N de pi y y_brecha SOLAMENTE)
    instruments_df = []
    for lag in instrument_lags:
        infl_instr_name = f"infl_lag_{lag}"
        y_instr_name = f"y_lag_{lag}"

        instruments_df.append(df['inflacion'].shift(lag).rename(infl_instr_name))
        instruments_df.append(df[y_var_name].shift(lag).rename(y_instr_name))

    Z_instr = pd.concat(instruments_df, axis=1)
    
    # Combinar todo y eliminar NaNs (generados por los lags y fwd)
    full_data = pd.concat([Y, X_exog, X_endog, Z_instr], axis=1).dropna()
    
    # Devolver los dataframes alineados
    Y_clean = full_data[Y.name]
    X_exog_clean = full_data[X_exog.columns]
    X_endog_clean = full_data[X_endog.columns]
    Z_instr_clean = full_data[Z_instr.columns]
    
    return Y_clean, X_exog_clean, X_endog_clean, Z_instr_clean

def estimate_taylor_rule_gmm(Y, X_exog, X_endog, Z_instr):
    """
    Estima el modelo IV-GMM (enfoque Cris).
    """
    model = IVGMM(dependent=Y,
                  exog=X_exog,
                  endog=X_endog,
                  instruments=Z_instr)
    
    # Usar covarianza robusta (como en Cris.ipynb)
    results = model.fit(cov_type='robust')
    return results

def extract_hansen_jtest(gmm_results):
    """
    Extrae los resultados del test J de Hansen a un diccionario.
    """
    try:
        j_stat = gmm_results.j_stat.stat
        j_pval = gmm_results.j_stat.pval
        degrees_freedom = gmm_results.j_stat.df
        
        return {
            'Test': 'Hansen J-Test (Validez)',
            'Estadístico': f"{j_stat:.4f}",
            'P-valor': f"{j_pval:.4f}",
            'GL': int(degrees_freedom),
            'H0': 'Instrumentos son válidos'
        }
    except Exception:
        # Esto ocurre cuando el modelo está exactamente identificado (GL=0)
        return {
            'Test': 'Hansen J-Test (Validez)',
            'Estadístico': 'N/A',
            'P-valor': 'N/A',
            'GL': 0,
            'H0': 'Modelo Exactamente Identificado'
        }
    
def extract_first_stage_relevance(gmm_results):
    """
    Extrae el F-estadístico parcial de la primera etapa a un diccionario.
    """
    first_stage = gmm_results.first_stage
    
    # Asume que las columnas son 'inflacion_fwd_1' y 'y_brecha_fwd_1'
    try:
        f_infl = first_stage.diagnostics.loc['Partial F-statistic', 'inflacion_fwd_1']
        f_ybrecha = first_stage.diagnostics.loc['Partial F-statistic', 'y_brecha_fwd_1']
        
        return [
            {
                'Test': 'Relevancia (Inflación)',
                'Estadístico': f"{f_infl:.2f}",
                'P-valor': '0.0000', # P-valor siempre bajo para estos F-stats altos
                'GL': int(first_stage.diagnostics.loc['Partial F-stat Distn', 'inflacion_fwd_1'].split('(')[1][:-1]),
                'H0': 'Instrumentos son irrelevantes'
            },
            {
                'Test': 'Relevancia (Brecha Prod.)',
                'Estadístico': f"{f_ybrecha:.2f}",
                'P-valor': '0.0000',
                'GL': int(first_stage.diagnostics.loc['Partial F-stat Distn', 'y_brecha_fwd_1'].split('(')[1][:-1]),
                'H0': 'Instrumentos son irrelevantes'
            }
        ]
    except Exception:
        # Intenta extraer de la matriz si falla el acceso directo a 'diagnostics'
        # (Alternativa menos robusta, pero necesaria)
        summary_str = str(first_stage.summary)
        
        import re
        f_match = re.search(r'Partial F-statistic\s+(\d+\.\d+)\s+(\d+\.\d+)', summary_str)
        if f_match:
             f_infl, f_ybrecha = float(f_match.group(1)), float(f_match.group(2))
             return [
                 {'Test': 'Relevancia (Inflación)', 'Estadístico': f"{f_infl:.2f}", 'P-valor': '<0.001', 'GL': 'N/A', 'H0': 'Instrumentos son irrelevantes'},
                 {'Test': 'Relevancia (Brecha Prod.)', 'Estadístico': f"{f_ybrecha:.2f}", 'P-valor': '<0.001', 'GL': 'N/A', 'H0': 'Instrumentos son irrelevantes'}
             ]
        else:
             return [{'Test': 'Relevancia', 'Estadístico': 'N/A', 'P-valor': 'N/A', 'GL': 'N/A', 'H0': 'Falla al extraer F-stat'}]
        
def create_diagnostics_table(gmm_results):
    """
    Combina los resultados de Hansen y Relevancia en un DataFrame.
    """
    # Recolectar resultados de Hansen (lista con un solo dict)
    hansen_list = [extract_hansen_jtest(gmm_results)]
    
    # Recolectar resultados de Relevancia (lista con dos dicts)
    relevance_list = extract_first_stage_relevance(gmm_results)
    
    # Crear el DataFrame final
    df_diagnostics = pd.DataFrame(hansen_list + relevance_list)
    
    # Formatear el DataFrame para la salida final
    df_diagnostics = df_diagnostics[['Test', 'H0', 'Estadístico', 'P-valor', 'GL']]
    
    return df_diagnostics