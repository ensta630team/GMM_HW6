import numpy as np
import matplotlib.pyplot as plt 
import matplotlib.dates as mdates
import statsmodels.api as sm 
import shutil
import os
from matplotlib.ticker import PercentFormatter
from functools import wraps

# Diccionario Global de Fuentes
FONT_SIZES = {'title': 16, 'label': 14, 'legend': 12, 'tick': 12, 'annotation': 10}

def is_latex_installed():
    """
    Verifica de forma robusta si LaTeX está instalado y es accesible en el PATH del sistema.
    """
    return shutil.which('latex') is not None

def configure_matplotlib_for_latex():
    """
    Configura Matplotlib para usar LaTeX si está disponible.
    (Utiliza el diccionario FONT_SIZES para ticks y labels)
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    
    if is_latex_installed():
        try:
            plt.rcParams.update({
                "text.usetex": True,
                "font.family": "serif",
                "font.serif": ["Computer Modern Roman"],
                "text.latex.preamble": r"\usepackage{amsmath}",
                "xtick.labelsize": FONT_SIZES.get('tick', 12),
                "ytick.labelsize": FONT_SIZES.get('tick', 12),
                "axes.labelsize": FONT_SIZES.get('label', 14)
            })
            # Intento de prueba simple para forzar un error si la configuración falla
            fig = plt.figure()
            plt.text(0.5, 0.5, r'$\alpha$') # Usar un caracter LaTeX
            plt.close(fig)

        except Exception:
            # Revertir si la prueba de LaTeX falla
            plt.rcParams.update({"text.usetex": False})
    else:
        plt.rcParams.update({
            "text.usetex": False,
            "font.family": "sans-serif",
            "xtick.labelsize": FONT_SIZES.get('tick', 12),
            "ytick.labelsize": FONT_SIZES.get('tick', 12),
            "axes.labelsize": FONT_SIZES.get('label', 14)
        })

def requires_latex_config(func):
    """
    Decorador que ejecuta configure_matplotlib_for_latex() antes de la función de ploteo.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        configure_matplotlib_for_latex()
        return func(*args, **kwargs)
    return wrapper

def save_figure(figure, path, **kwargs):
    """
    Guarda una figura de matplotlib en la ruta especificada.
    """
    dirpath = os.path.dirname(path)
    os.makedirs(dirpath, exist_ok=True)
    figure.savefig(path, bbox_inches='tight', dpi=300, **kwargs)

@requires_latex_config # Keep the decorator
def plot_hp(cycle, trend, lbda=14400, fig=None, ax=None):
    ax.plot(cycle, color='darkgreen', label='Ciclo (Brecha)')
    
    ax.plot(trend, color='darkred', label=r'Tendencia HP ($\lambda=$'+'{})'.format(lbda)) 
    
    ax.legend(fontsize=FONT_SIZES.get('legend', 12))
    ax.set_ylabel('IMACEC ($y_t$)', fontsize=FONT_SIZES.get('label', 14))
    
    fig.autofmt_xdate()
    return fig, ax

@requires_latex_config
def plot_seasonal(data, seasonal, deseasonalized, fig, axes):
    """
    Grafica la serie original y su componente estacional.
    """
    
    axes[0].plot(data['IMACEC'], color='darkgreen', label='IMACEC Original')
    axes[0].set_title('IMACEC Original', fontsize=FONT_SIZES.get('title', 16))
    # axes[0].legend(fontsize=FONT_SIZES.get('legend', 12)) # <--- (Opcional)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(seasonal, color='darkred', label='Componente Estacional')
    axes[1].set_title('Componente Estacional Estimado', fontsize=FONT_SIZES.get('title', 16))
    # axes[1].legend(fontsize=FONT_SIZES.get('legend', 12)) # <--- (Opcional)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(deseasonalized, color='darkblue', label='Serie Desestacionalizada')
    axes[2].set_title('Serie Desestacionalizada', fontsize=FONT_SIZES.get('title', 16))
    # axes[2].legend(fontsize=FONT_SIZES.get('legend', 12)) # <--- (Opcional)
    axes[2].grid(True, alpha=0.3)

    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    formatter = mdates.AutoDateFormatter(locator)
    
    for ax in axes:
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        ax.set_ylabel('IMACEC ($y_t$)', fontsize=FONT_SIZES.get('label', 14)) 

    fig.autofmt_xdate(rotation=30, ha='right')
    fig.tight_layout()
    return fig, axes

@requires_latex_config
def plot_brecha_inflacion(data_proc, fig, axes):
    """
    Grafica la brecha del producto y la inflación en dos subplots separados.

    Argumentos:
        data_proc (pd.DataFrame): DataFrame que contiene 'output_gap' e 'inflacion'.
        fig (matplotlib.figure.Figure): La figura donde graficar.
        axes (array-like of matplotlib.axes.Axes): Los ejes (subplots) a usar (espera 2).
    """
    if len(axes) < 2:
        raise ValueError("Esta función requiere al menos dos ejes (subplots).")

    # --- Plot 1: Brecha del Producto ---
    axes[0].plot(data_proc['y_brecha'], color='darkblue', label=r'Brecha del Producto ($\tilde{y}_t$)')
    axes[0].set_title(r'Brecha del Producto Estimada ($\tilde{y}_t$)', fontsize=FONT_SIZES.get('title', 16))
    axes[0].set_ylabel(r'Desvío \% del Potencial', fontsize=FONT_SIZES.get('label', 14))
    axes[0].axhline(0, color='grey', linestyle='--', linewidth=0.8) # Línea en cero
    axes[0].grid(True, alpha=0.3)

    # --- Plot 2: Inflación ---
    axes[1].plot(data_proc['inflacion'], color='darkred', label=r'Inflación Interanual ($\pi_t$)')
    axes[1].set_title(r'Inflación Interanual ($\pi$)', fontsize=FONT_SIZES.get('title', 16))
    axes[1].set_ylabel(r'Variación % Anual IPC', fontsize=FONT_SIZES.get('label', 14))
    axes[1].grid(True, alpha=0.3)

    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    formatter = mdates.AutoDateFormatter(locator) # Usar AutoDateFormatter para formato estándar
    
    for ax in axes[:2]: # Aplicar solo a los dos primeros ejes usados
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        ax.tick_params(axis='x', labelsize=FONT_SIZES.get('tick', 12)) # Asegurar tamaño de ticks X
        ax.tick_params(axis='y', labelsize=FONT_SIZES.get('tick', 12)) # Asegurar tamaño de ticks Y
        # xlabel se puede poner fuera si es común
        ax.set_xlabel('Periodo', fontsize=FONT_SIZES.get('label', 14))

    fig.autofmt_xdate(rotation=30, ha='right') # Rotar fechas para legibilidad
    fig.tight_layout() # Ajustar espaciado

    return fig, axes

@requires_latex_config
def plot_instrument_relevance(relevance_results, fig, axes):
    """
    Grafica el Estadístico F de relevancia de instrumentos para la primera etapa
    de la inflación y la brecha del producto en dos subplots.

    Argumentos:
        relevance_results (pd.DataFrame): DataFrame con el Estadístico F, 
                                          con columnas 'inflacion_fwd_1' y 'y_brecha_fwd_1'.
        fig (matplotlib.figure.Figure): La figura donde graficar.
        axes (array-like of matplotlib.axes.Axes): Los ejes (subplots) a usar (espera 2).
    """
    if len(axes) < 2:
        raise ValueError("Esta función requiere al menos dos ejes (subplots).")

    try:
        numerical_lags = relevance_results.index.str.split('-').str[-1].astype(int)
    except AttributeError:
        # En caso de que el índice ya sea numérico
        numerical_lags = relevance_results.index.astype(int)
        
    # Umbral de Instrumentos Débiles (Stock & Yogo, F=10 como 'rule of thumb')
    F_WEAK_THRESHOLD = 10 

    # --- Plot 1: Relevancia para Inflación ---
    ax0 = axes[0]
    ax0.plot(numerical_lags, relevance_results['inflacion_fwd_1'], 
             marker='o', linestyle='-', color='darkred', 
             label=r'Estadístico $F$')
    
    # Línea de umbral F=10
    ax0.axhline(F_WEAK_THRESHOLD, color='grey', linestyle='--', linewidth=1.2, 
                label=r'Umbral $F \ge 10$')
    
    ax0.set_title('Relevancia de Instrumentos\n'+r'para Inflación ($\pi_{t+1}$)', 
                  fontsize=FONT_SIZES.get('title', 16))
    ax0.set_ylabel(r'Estadístico $F$', fontsize=FONT_SIZES.get('label', 14))
    ax0.set_xlabel('Número de Rezagos ($k$)', fontsize=FONT_SIZES.get('label', 14))
    ax0.set_xticks(numerical_lags)
    ax0.legend(fontsize=FONT_SIZES.get('legend', 12))
    ax0.grid(True, alpha=0.3)

    locator = mdates.AutoDateLocator(minticks=6, maxticks=10)
    ax0.xaxis.set_major_locator(locator)
    
    # --- Plot 2: Relevancia para Brecha del Producto ---
    ax1 = axes[1]
    ax1.plot(numerical_lags, relevance_results['y_brecha_fwd_1'], 
             marker='o', linestyle='-', color='darkblue', 
             label=r'Estadístico $F$')
    
    # Línea de umbral F=10
    ax1.axhline(F_WEAK_THRESHOLD, color='grey', linestyle='--', linewidth=1.2, 
                label=r'Umbral $F \ge 10$')
    
    ax1.set_title('Relevancia de Instrumentos\n'+r'para Brecha del Producto ($\tilde{y}_{t+1}$)', 
                  fontsize=FONT_SIZES.get('title', 16))
    ax1.set_ylabel(r'Estadístico $F$', fontsize=FONT_SIZES.get('label', 14))
    ax1.set_xlabel('Número de Rezagos ($k$)', fontsize=FONT_SIZES.get('label', 14))
    ax1.set_xticks(numerical_lags)
    ax1.legend(fontsize=FONT_SIZES.get('legend', 12))
    ax1.grid(True, alpha=0.3)
    locator = mdates.AutoDateLocator(minticks=6, maxticks=10)
    ax1.xaxis.set_major_locator(locator)

    fig.tight_layout()

    return fig, axes

@requires_latex_config 
def plot_cusum(model_resid, times, title, fig, ax):
    """
    Grafica el test CUSUM de los residuos del modelo (enfoque Cris y Roberto).
    """

    rec_resid = sm.OLS(model_resid, np.ones_like(model_resid)).fit().resid.cumsum()
    n = len(rec_resid)
    conf = 1.946 * np.sqrt(np.arange(1, n+1))
    
    ax.fill_between(times, conf, -conf, color='red', alpha=0.1, label=r'Banda de 95\%')

    ax.plot(times, rec_resid, color='darkblue', label='CUSUM de Residuos')

    ax.plot(times, conf, color='darkred', linestyle='--')
    ax.plot(times,-conf, color='darkred', linestyle='--', label=r'Límite inferior (95\%)')
    
    ax.set_title(f'Test CUSUM \n {title}', fontsize=FONT_SIZES.get('title', 16))
    ax.set_xlabel('Observaciones', fontsize=FONT_SIZES.get('label', 14))
    ax.set_ylabel('CUSUM acumulado', fontsize=FONT_SIZES.get('label', 14))
    ax.legend(fontsize=FONT_SIZES.get('legend', 12))
    
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate(rotation=30, ha='right')
    fig.tight_layout()
    return fig, ax

@requires_latex_config 
def plot_cusum_ar(model_results, 
                  title, 
                  fig, 
                  ax):
    """
    Grafica el test CUSUM para los residuos de un modelo OLS (AR).
    """    
    model_resid = model_results.resid
    rec_resid = sm.OLS(model_resid, np.ones_like(model_resid)).fit().resid.cumsum()
    n = len(rec_resid)
    
    # Límites de Confianza al 95% 
    conf = 1.946 * np.sqrt(np.arange(1, n + 1))
    times = model_resid.index
    
    # NUEVO: Rellenar el área de confianza
    ax.fill_between(times, conf, -conf, color='red', alpha=0.1, label=r'Banda de 95\%')

    ax.plot(times, rec_resid, label='CUSUM de Residuos', color='darkblue')
    ax.plot(times, conf, color='darkred', linestyle='--', label=r'Límite superior (95\%)')
    ax.plot(times, -conf, color='darkred', linestyle='--')
    
    # --- Formato y Títulos ---
    ax.set_title(f'Test CUSUM \n {title}', fontsize=FONT_SIZES.get('title', 16))
    ax.set_xlabel('Período', fontsize=FONT_SIZES.get('label', 14))
    ax.set_ylabel('Suma Acumulada', fontsize=FONT_SIZES.get('label', 14))
    
    # Se debe añadir el legend en esta función para que se muestre la nueva etiqueta

    locator = mdates.AutoDateLocator(minticks=6, maxticks=10)
    formatter = mdates.AutoDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate(rotation=30, ha='right')
    fig.tight_layout()
    return fig, ax

@requires_latex_config
def plot_ar_information_criteria(df_criterios, best_criterion, fig, ax):
    """
    Grafica los Criterios de Información (AIC, BIC, HQIC) para la selección de rezagos AR(k).
    Marca el valor mínimo del criterio especificado.

    Argumentos:
        df_criterios (pd.DataFrame): DataFrame con columnas 'AIC', 'BIC', etc., y Lag como índice.
        best_criterion (str): El nombre del criterio a usar para la selección ('AIC', 'BIC', 'HQIC (Manual)').
        fig (matplotlib.figure.Figure): La figura donde graficar.
        ax (matplotlib.axes.Axes): El eje (subplot) a usar.
    """
    
    # 1. Identificar el punto óptimo (el mínimo del criterio seleccionado)
    if best_criterion not in df_criterios.columns:
        # Fallback si el nombre del criterio es incorrecto
        best_criterion = 'BIC' 
        
    min_value = df_criterios[best_criterion].min()
    min_lag = df_criterios[best_criterion].idxmin()

    # 2. Plotear todos los criterios
    colors = {'AIC': 'darkblue', 
              'BIC': 'darkred', 
              'HQIC': 'darkgreen'}
    
    for col in df_criterios.columns:
        color = colors.get(col, 'gray') # Usar gris para columnas no esperadas
        
        # Graficar la línea
        ax.plot(df_criterios.index, df_criterios[col], 
                marker='o', markersize=3, linestyle='-', color=color, 
                label=col)

    # 3. Marcar el punto óptimo
    ax.plot(min_lag, min_value, 
            marker='*', markersize=10, color='black', 
            label=f'{best_criterion} Óptimo (k={min_lag})',
            zorder=5) # zorder=5 asegura que el marcador esté al frente

    # 4. Formato de la figura
    ax.set_title(r'Selección de Rezagos AR($k$): Criterios de Información', 
                  fontsize=FONT_SIZES.get('title', 16))
    ax.set_xlabel('Número de Rezagos ($k$)', fontsize=FONT_SIZES.get('label', 14))
    ax.set_ylabel('Valor del Criterio', fontsize=FONT_SIZES.get('label', 14))
    
    # Asegurar ticks enteros en el eje X
    ax.set_xticks(df_criterios.index)
    
    # Colocar la leyenda fuera de los márgenes del gráfico
    ax.legend(fontsize=FONT_SIZES.get('legend', 12), 
              loc='upper left', 
              bbox_to_anchor=(0., 0.35), ncol=2)


    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    locator = mdates.AutoDateLocator(minticks=5, maxticks=10)
    ax.xaxis.set_major_locator(locator)
    return fig, ax

def format_ar_criteria_table(df_criterios, best_criterion):
    """
    Formatea la tabla de Criterios de Información (AIC, BIC, HQIC)
    colocando un marcador (*) junto al valor mínimo para el criterio especificado.

    Args:
        df_criterios (pd.DataFrame): DataFrame con los criterios por Lag.
        best_criterion (str): Nombre del criterio a usar para la selección ('AIC', 'BIC', 'HQIC (Manual)', etc.).

    Returns:
        str: La tabla formateada en formato Markdown.
    """
    
    df = df_criterios.copy()
    
    if best_criterion not in df.columns:
        raise ValueError(f"El criterio '{best_criterion}' no se encuentra en las columnas del DataFrame. Columnas disponibles: {list(df.columns)}")

    min_index = df[best_criterion].idxmin()

    criteria_cols = [col for col in df.columns if df[col].dtype in [np.float64, np.float32]]
    
    def format_and_mark(col):
        formatted_col = col.map(lambda x: f"{x:.4f}")
        
        if col.name == best_criterion:
            formatted_col.loc[min_index] += ' *'
        
        return formatted_col

    for col_name in criteria_cols:
        df[col_name] = format_and_mark(df[col_name])
            
    return df.to_markdown()


@requires_latex_config
def plot_gmm_fit(time_index, Y, Y_hat_gmm, fig=None, ax=None, colors=None, fontsize=None, **kwargs):
    """
    Grafica la serie real (Y) vs. la serie estimada (Y_hat_gmm) en un índice de tiempo.
    
    Argumentos:
    - time_index: Índice de tiempo para el eje X.
    - Y: Serie de datos reales (ej. Inflación Real).
    - Y_hat_gmm: Serie de datos estimados (ej. Estimación GMM).
    - fig, ax: Figura y ejes de Matplotlib (opcional).
    - colors: Lista de colores (opcional).
    - fontsize: Tamaño de fuente base (opcional).
    - **kwargs: Argumentos adicionales como:
        - figsize: (tupla) Tamaño de la figura, ej. (12, 6).
        - title: (str) Título del gráfico.
        - xlabel: (str) Etiqueta del eje X.
        - ylabel: (str) Etiqueta del eje Y.
        - labels: (list) Lista de etiquetas para [Real, Estimada, Meta].
        - meta_value: (float) Valor para la línea horizontal de meta.
        - use_percent_formatter: (bool) Si es True, formatea el eje Y como porcentaje.
        - save_path: (str) Ruta para guardar la imagen.
    """
    
    if fig is None and ax is None:
        figsize = kwargs.get('figsize', (12, 6))
        fig, ax = plt.subplots(figsize=figsize)

    if colors is None:
        colors = ['darkblue', 'darkred', 'black']
    
    if fontsize is None:
        fontsize = 12

    title = kwargs.get('title', 'Inflación Mensual: Real vs. Estimada por GMM')
    xlabel = kwargs.get('xlabel', 'Fecha')
    ylabel = kwargs.get('ylabel', 'Tasa de Inflación Mensual')
    labels = kwargs.get('labels', ['Inflación Real', 'Inflación Estimada (GMM)', 'Meta'])
    meta_value = kwargs.get('meta_value', 0.0025)
    save_path = kwargs.get('save_path', None)
    
    ax.plot(time_index, Y, label=labels[0], color=colors[0], linewidth=1.5)

    ax.plot(time_index, Y_hat_gmm, label=labels[1], color=colors[1], linestyle='--', linewidth=1.5)

    meta_label = f'{labels[2]} ({meta_value*100:.2f}% mensual)'
    ax.axhline(y=meta_value, color=colors[2], linestyle=':', linewidth=1.5, label=meta_label)

    ax.set_title(title, fontsize=fontsize * 1.3) # Título un poco más grande
    ax.set_xlabel(xlabel, fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    ax.legend(fontsize=fontsize * 0.9) # Leyenda un poco más pequeña
    ax.grid(True, linestyle=':', alpha=0.6)

    if kwargs.get('use_percent_formatter', True):
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=2))

    return fig, ax


@requires_latex_config # Decorador importado de plot.py
def plot_cusum_graphic(cusum_stat, banda_superior, banda_inferior,
                       fig=None, ax=None, colors=None, **kwargs):
    """
    Grafica los resultados pre-calculados del test CUSUM, usando FONT_SIZES de plot.py.

    Argumentos:
    - cusum_stat: (np.array) Vector de la estadística CUSUM acumulada.
    - banda_superior: (np.array) Vector de la banda de confianza superior.
    - banda_inferior: (np.array) Vector de la banda de confianza inferior.
    - fig, ax: Figura y ejes de Matplotlib (opcional).
    - colors: Lista de colores [estadística, bandas] (opcional).
    - **kwargs: Argumentos adicionales como:
        - figsize: (tupla) Tamaño de la figura, ej. (10, 6).
        - title: (str) Título del gráfico.
        - xlabel: (str) Etiqueta del eje X.
        - ylabel: (str) Etiqueta del eje Y.
        - save_path: (str) Ruta para guardar la imagen (usa save_figure de plot.py).
        - time_index: (pd.Index o np.array) Índice de tiempo/numérico para el eje X.
        - legend_label_stat: (str) Etiqueta para la estadística CUSUM.
        - legend_label_bands: (str) Etiqueta para las bandas de confianza.
    """
    if fig is None or ax is None:
        figsize = kwargs.get('figsize', (10, 6))
        fig, ax = plt.subplots(figsize=figsize)

    if colors is None:
        colors = ['darkblue', 'darkred'] # Azul para estadística, Naranja para bandas

    T = len(cusum_stat)
    time_index = kwargs.get('time_index', np.arange(T)) # Usa números si no se provee índice
    if len(time_index) != T:
        print("Warning: time_index length doesn't match cusum_stat length. Using numerical index.")
        time_index = np.arange(T)

    legend_label_stat = kwargs.get('legend_label_stat', 'Estadístico CUSUM')
    legend_label_bands = kwargs.get('legend_label_bands', 'Bandas 95\%')

    ax.plot(time_index, cusum_stat, label=legend_label_stat, color=colors[0], linewidth=1.5)
    ax.plot(time_index, banda_superior, color=colors[1], linestyle='--', label=legend_label_bands)
    ax.plot(time_index, banda_inferior, color=colors[1], linestyle='--')
    ax.axhline(y=0, color='gray', linewidth=0.5)

    title = kwargs.get('title', 'Test CUSUM \n(Estabilidad de Coeficientes)')
    xlabel = kwargs.get('xlabel', 'Observaciones (Tiempo)')
    ylabel = kwargs.get('ylabel', 'CUSUM')

    ax.set_title(title, fontsize=FONT_SIZES.get('title', 16))
    ax.set_xlabel(xlabel, fontsize=FONT_SIZES.get('label', 14))
    ax.set_ylabel(ylabel, fontsize=FONT_SIZES.get('label', 14))
    ax.legend(fontsize=FONT_SIZES.get('legend', 12))
    ax.grid(True, alpha=0.5)
    ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES.get('tick', 12))

    return fig, ax


@requires_latex_config # Decorador importado de plot.py
def plot_cusum_sq_graphic(cusum_sq_stat, banda_superior_sq, banda_inferior_sq,
                          fig=None, ax=None, colors=None, **kwargs):
    """
    Grafica los resultados pre-calculados del test CUSUM Cuadrático, usando FONT_SIZES de plot.py.

    Argumentos:
    - cusum_sq_stat: (np.array) Vector de la estadística CUSUM-sq acumulada.
    - banda_superior_sq: (np.array) Vector de la banda de confianza superior.
    - banda_inferior_sq: (np.array) Vector de la banda de confianza inferior.
    - fig, ax: Figura y ejes de Matplotlib (opcional).
    - colors: Lista de colores [estadística, bandas, media] (opcional).
    - **kwargs: Argumentos adicionales como:
        - figsize: (tupla) Tamaño de la figura, ej. (10, 6).
        - title: (str) Título del gráfico.
        - xlabel: (str) Etiqueta del eje X.
        - ylabel: (str) Etiqueta del eje Y.
        - save_path: (str) Ruta para guardar la imagen (usa save_figure de plot.py).
        - time_index: (pd.Index o np.array) Índice de tiempo/numérico para el eje X.
        - plot_mean_line: (bool) Si es True, grafica la línea de media esperada (requiere 'linea_media' en kwargs).
        - linea_media: (np.array) Vector de la línea media esperada (necesario si plot_mean_line=True).
        - legend_label_stat: (str) Etiqueta para la estadística CUSUM-sq.
        - legend_label_bands: (str) Etiqueta para las bandas de confianza.
        - legend_label_mean: (str) Etiqueta para la línea media.
    """
    if fig is None or ax is None:
        figsize = kwargs.get('figsize', (10, 6))
        fig, ax = plt.subplots(figsize=figsize)

    if colors is None:
        colors = ['darkblue', 'darkred', 'darkgreen'] # Azul stat, Naranja bandas, Gris media

    T = len(cusum_sq_stat)
    time_index = kwargs.get('time_index', np.arange(T)) # Usa números si no se provee índice
    if len(time_index) != T:
        print("Warning: time_index length doesn't match cusum_sq_stat length. Using numerical index.")
        time_index = np.arange(T)

    legend_label_stat = kwargs.get('legend_label_stat', 'Estadístico CUSUM-sq')
    legend_label_bands = kwargs.get('legend_label_bands', 'Bandas 95%')
    legend_label_mean = kwargs.get('legend_label_mean', 'Media Esperada')

    ax.plot(time_index, cusum_sq_stat, label=legend_label_stat, color=colors[0], linewidth=1.5)
    ax.plot(time_index, banda_superior_sq, color=colors[1], linestyle='--', label=legend_label_bands)
    ax.plot(time_index, banda_inferior_sq, color=colors[1], linestyle='--')

    if kwargs.get('plot_mean_line', False):
        linea_media = kwargs.get('linea_media')
        if linea_media is not None and len(linea_media) == T:
             ax.plot(time_index, linea_media, color=colors[2], linestyle=':', label=legend_label_mean)
        else:
             print("Warning: 'linea_media' not provided or incorrect length for plot_mean_line=True.")


    title = kwargs.get('title', 'Test CUSUM Cuadrático \n(Estabilidad de Varianza)')
    xlabel = kwargs.get('xlabel', 'Observaciones (Tiempo)')
    ylabel = kwargs.get('ylabel', 'CUSUM de Cuadrados')

    ax.set_title(title, fontsize=FONT_SIZES.get('title', 16))
    ax.set_xlabel(xlabel, fontsize=FONT_SIZES.get('label', 14))
    ax.set_ylabel(ylabel, fontsize=FONT_SIZES.get('label', 14))
    ax.legend(fontsize=FONT_SIZES.get('legend', 12))
    ax.grid(True, alpha=0.5)
    ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES.get('tick', 12))

    save_path = kwargs.get('save_path', None)
    if save_path:
        save_figure(fig, save_path)

    return fig, ax

@requires_latex_config 
def plot_cusum_sq_graphic(cusum_sq_stat, banda_superior_sq, banda_inferior_sq,
                          fig=None, ax=None, colors=None, **kwargs):
    """
    Grafica los resultados pre-calculados del test CUSUM Cuadrático, usando FONT_SIZES de plot.py.

    Argumentos:
    - cusum_sq_stat: (np.array) Vector de la estadística CUSUM-sq acumulada.
    - banda_superior_sq: (np.array) Vector de la banda de confianza superior.
    - banda_inferior_sq: (np.array) Vector de la banda de confianza inferior.
    - fig, ax: Figura y ejes de Matplotlib (opcional).
    - colors: Lista de colores [estadística, bandas, media] (opcional).
    - **kwargs: Argumentos adicionales como:
        - figsize: (tupla) Tamaño de la figura, ej. (10, 6).
        - title: (str) Título del gráfico.
        - xlabel: (str) Etiqueta del eje X.
        - ylabel: (str) Etiqueta del eje Y.
        - save_path: (str) Ruta para guardar la imagen (usa save_figure de plot.py).
        - time_index: (pd.Index o np.array) Índice de tiempo/numérico para el eje X.
        - plot_mean_line: (bool) Si es True, grafica la línea de media esperada (requiere 'linea_media' en kwargs).
        - linea_media: (np.array) Vector de la línea media esperada (necesario si plot_mean_line=True).
        - legend_label_stat: (str) Etiqueta para la estadística CUSUM-sq.
        - legend_label_bands: (str) Etiqueta para las bandas de confianza.
        - legend_label_mean: (str) Etiqueta para la línea media.
    """
    # 1. --- Configuración de Figura y Ejes ---
    if fig is None or ax is None:
        figsize = kwargs.get('figsize', (10, 6))
        fig, ax = plt.subplots(figsize=figsize)

    # 2. --- Configuración de Estilos ---
    if colors is None:
        colors = ['darkblue', 'darkred', 'darkgreen'] # Azul stat, Naranja bandas, Gris media

    # 3. --- Eje de Tiempo ---
    T = len(cusum_sq_stat)
    time_index = kwargs.get('time_index', np.arange(T)) # Usa números si no se provee índice
    if len(time_index) != T:
        print("Warning: time_index length doesn't match cusum_sq_stat length. Using numerical index.")
        time_index = np.arange(T)

    # 4. --- Lógica del Gráfico ---
    legend_label_stat = kwargs.get('legend_label_stat', 'Estadístico CUSUM-sq')
    legend_label_bands = kwargs.get('legend_label_bands', 'Bandas 95%')
    legend_label_mean = kwargs.get('legend_label_mean', 'Media Esperada')

    ax.plot(time_index, cusum_sq_stat, label=legend_label_stat, color=colors[0], linewidth=1.5)
    ax.plot(time_index, banda_superior_sq, color=colors[1], linestyle='--', label=legend_label_bands)
    ax.plot(time_index, banda_inferior_sq, color=colors[1], linestyle='--')

    if kwargs.get('plot_mean_line', False):
        linea_media = kwargs.get('linea_media')
        if linea_media is not None and len(linea_media) == T:
             ax.plot(time_index, linea_media, color=colors[2], linestyle=':', label=legend_label_mean)
        else:
             print("Warning: 'linea_media' not provided or incorrect length for plot_mean_line=True.")


    title = kwargs.get('title', 'Test CUSUM Cuadrático \n(Estabilidad de Varianza)')
    xlabel = kwargs.get('xlabel', 'Observaciones (Tiempo)')
    ylabel = kwargs.get('ylabel', 'CUSUM de Cuadrados')

    ax.set_title(title, fontsize=FONT_SIZES.get('title', 16))
    ax.set_xlabel(xlabel, fontsize=FONT_SIZES.get('label', 14))
    ax.set_ylabel(ylabel, fontsize=FONT_SIZES.get('label', 14))
    ax.legend(fontsize=FONT_SIZES.get('legend', 12))
    ax.grid(True, alpha=0.5)
    ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES.get('tick', 12))

    save_path = kwargs.get('save_path', None)
    if save_path:
        save_figure(fig, save_path)

    return fig, ax


@requires_latex_config 
def plot_phillips_enfoque2_fit(reales, predicciones, 
                               fig=None, ax=None, colors=None, **kwargs):
    """
    Grafica la Serie de Inflación Real vs. Predicha del Enfoque 2, 
    usando FONT_SIZES estándar.

    Argumentos:
    - reales: (np.array) Serie de inflación real (ordenada cronológicamente).
    - predicciones: (np.array) Serie de inflación predicha (ordenada cronológicamente).
    - fig, ax: Figura y ejes de Matplotlib. Se espera un solo 'ax'.
    - colors: Lista de colores [real, predicha] (opcional).
    - **kwargs: Argumentos adicionales como:
        - figsize: (tupla) Tamaño de la figura, ej. (10, 6).
        - title: (str) Título del gráfico.
        - xlabel: (str) Etiqueta del eje X.
        - ylabel: (str) Etiqueta del eje Y.
        - save_path: (str) Ruta para guardar la imagen (usa save_figure).
        - save_dpi: (int) DPI para guardar (default 1000 del script original).
        - save_format: (str) Formato para guardar (default 'jpg' del script original).
    """
    

    if fig is None or ax is None:
        print("Advertencia: Se recomienda crear fig y ax antes de llamar a la función.")
        figsize = kwargs.get('figsize', (10, 6))
        fig, ax = plt.subplots(figsize=figsize)


    if colors is None:
        colors = ['darkblue', 'darkred']


    ax.plot(reales, label="Serie Inflación Real", color=colors[0], linewidth=1.5)
    ax.plot(predicciones, label="Serie Inflación Predicha", color=colors[1], linestyle='--', linewidth=1.2)

    title = kwargs.get('title', 'Serie de Inflación Real y Predicha (Enfoque 2)')
    xlabel = kwargs.get('xlabel', 'Periodos')
    ylabel = kwargs.get('ylabel', 'Inflación')
    
    ax.set_title(title, fontsize=FONT_SIZES.get('title', 16))
    ax.set_xlabel(xlabel, fontsize=FONT_SIZES.get('label', 14))
    ax.set_ylabel(ylabel, fontsize=FONT_SIZES.get('label', 14))
    ax.legend(fontsize=FONT_SIZES.get('legend', 12))
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', which='major', labelsize=FONT_SIZES.get('tick', 12))

    fig.tight_layout()
    return fig, ax