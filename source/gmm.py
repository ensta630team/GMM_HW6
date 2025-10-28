import numpy as np
from scipy.stats import kstwobign


def cusum_de_residuos(residuos, k, T):
    """
    Calcula el CUSUM y p-value a partir de un array de residuos ya calculado.
    """
    residuos = np.asarray(residuos).flatten()
    T_eff = len(residuos) # Número de residuos
    
    sigma_hat = np.sqrt(np.sum(residuos**2) / (T - k))
    
    if sigma_hat < 1e-10:
        return 1.0 # Estabilidad perfecta si no hay varianza

    # Calcular la estadística CUSUM (S_t)
    cusum_statistic_series = np.cumsum(residuos) / sigma_hat

    # Calcular el valor máximo de la estadística del test
    max_abs_cusum = np.max(np.abs(cusum_statistic_series))
    
    # Estadística converge a Kolmogorov-Smirnov
    test_statistic = max_abs_cusum / np.sqrt(T_eff)

    # Calcular el p-value
    p_value = kstwobign.sf(test_statistic) # sf = 1 - cdf

    return np.clip(p_value, 0.0, 1.0)

def own_cumsum(model_results):
    """
    Realiza el test CUSUM de estabilidad de parámetros desde cero
    y calcula el p-value exacto.

    Retorna:
        float: El p-value del test.
    """
    y = np.asarray(model_results.model.endog)
    X = np.asarray(model_results.model.exog)
    T, k = X.shape
       
    min_obs_for_test = k + 2 
    if T < min_obs_for_test:
        print(f"      [WARN] CUSUM: Insuficientes observaciones (T={T}, k={k}). Requerido >= {min_obs_for_test}.")
        return 1.0 
        
    recursive_residuals = []

    for t in range(k, T): 
        X_t = X[:t, :]
        y_t = y[:t]
        
        try:
            XTX_inv = np.linalg.inv(X_t.T @ X_t)
            beta_t = XTX_inv @ X_t.T @ y_t
        except np.linalg.LinAlgError:
            print(f"      [WARN] CUSUM: Matriz singular al calcular beta_t en t={t}. Asumiendo p=0.0.")
            return 0.0 

        x_point = X[t, :]
        forecast_error = y[t] - x_point @ beta_t
        variance = 1 + x_point @ XTX_inv @ x_point 
        
        if variance <= 1e-10: 
             print(f"      [WARN] CUSUM: Varianza del error de pronóstico muy baja en t={t}. Asumiendo p=0.0.")
             return 0.0

        w_t = forecast_error / np.sqrt(variance)
        recursive_residuals.append(w_t)
        
    recursive_residuals = np.array(recursive_residuals)

    if len(recursive_residuals) < 2: 
        print(f"      [WARN] CUSUM: Residuos recursivos insuficientes ({len(recursive_residuals)}). Asumiendo p=1.0.")
        return 1.0


    sigma_hat = np.std(recursive_residuals, ddof=1) 
    if sigma_hat < 1e-10: 
        print(f"      [WARN] CUSUM: Desviación estándar de residuos recursivos muy baja. Asumiendo p=1.0 (estabilidad perfecta).")
        return 1.0 

    cusum_statistic_series = np.cumsum(recursive_residuals) / sigma_hat

    T_eff = len(recursive_residuals)
    max_abs_cusum = np.max(np.abs(cusum_statistic_series))
    test_statistic = max_abs_cusum / np.sqrt(T_eff)
    p_value = kstwobign.sf(test_statistic) 

    return np.clip(p_value, 0.0, 1.0)
