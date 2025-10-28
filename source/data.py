import pandas as pd 


def load_data(filepath='base_25.xls'):
    """
    Carga y limpia los datos desde el archivo .xls o .csv.
    """
    try:
        # Intenta leer CSV primero
        data = pd.read_csv(filepath)
    except Exception as e:
        # Si falla, lee el Excel
        data = pd.read_excel(filepath, skiprows=2)
    
    # Asegurarse de que 'Periodo' sea datetime y ponerlo como índice
    data['Periodo'] = pd.to_datetime(data['Periodo'])
    data = data.set_index('Periodo')
    data = data.dropna()
    return data



