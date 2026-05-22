"""Nodos para procesamiento de datos"""
from pathlib import Path
from typing import Dict
import pandas as pd
from evaluacion_parcial_2_pcd.data_preprocessing import (
    load_raw_datasets, clean_datasets
)


def load_and_preprocess_data() -> Dict[str, pd.DataFrame]:
    """Carga datos crudos desde data/01_raw/ y los limpia"""
    data_path = Path('data/01_raw')
    datasets = load_raw_datasets(data_path)
    cleaned = clean_datasets(datasets)
    return cleaned
