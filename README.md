# Modelos Econométricos GMM: Regla de Taylor y Curva de Phillips

Este repositorio contiene el código y los análisis para la estimación econométrica de dos modelos macroeconómicos clave:

1. Una Regla de Taylor forward-looking (análisis principal en `taylor.ipynb`).
2. Una Curva de Phillips (análisis en `GMM_philllips.ipynb`).

Ambos modelos se estiman utilizando el Método Generalizado de Momentos (GMM) con Variables Instrumentales (VI).

### Estructura del Repositorio

- `/taylor.ipynb`: Notebook principal con el análisis de la Regla de Taylor (procesamiento de datos, estimación GMM, tests de diagnóstico y gráficos).
- `/GMM_philllips.ipynb`: Notebook secundario con el análisis GMM de una Curva de Phillips.
- `/source/`: Módulos de Python con funciones auxiliares refactorizadas:
- `data.py`: Funciones para la carga y transformación de datos (ej. filtro HP).
- `estimate.py`: Funciones para ejecutar las estimaciones GMM/IV.
- `plot.py`: Funciones estandarizadas para generar gráficos con Matplotlib.
- `taylor.py`: Funciones específicas del modelo de Taylor.
- `gmm.py`: Funciones GMM adicionales (ej. para la Curva de Phillips).
- `/data/`: Contiene los datos crudos (base_25.csv).
- `/figures/`: Gráficos generados por los notebooks (PDF).
- `/read/`: Artículos académicos y referencias teóricas (PDF).

### Instalación y Uso

(Opcional pero recomendado) Crear y activar un entorno virtual:
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

Instalar las dependencias necesarias:
```bash
pip install -r requirements.txt
```
