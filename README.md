# App de Stacking para el rendimiento físico en atletas

Modelo híbrido (ensemble Stacking) que predice y clasifica el nivel de rendimiento físico
(velocidad, flexibilidad, fuerza y resistencia) a partir de indicadores morfológicos.

## Instalación y uso
```bash
pip install -r requirements.txt
streamlit run app.py
```
Los archivos `.py` deben estar en la misma carpeta.

## Archivos
- `app.py`: interfaz (carga de datos, entrenamiento, resultados, predicción de un atleta).
- `stacking_core.py`: limpieza, preprocesamiento, selección de variables, modelos base (XGBoost, Random Forest, SVM, LightGBM, Regresión logística, Gradient Boosting, KNN, Red Neuronal), stacking con metamodelo XGBoost, métricas y curvas ROC.

## Formato de los datos (CSV o Excel)
| Tipo | Columnas |
|---|---|
| Indicadores morfológicos | `peso_kg`, `talla_cm`, `imc` (opcional, se calcula), `masa_muscular_kg`, `grasa_pct`, `perimetro_muslo_cm`, `perimetro_pantorrilla_cm` |
| Pruebas (numéricas) | `sprint_s`, `sit_reach_cm`, `fuerza_kg`, `yoyo_m` |
| Niveles ya definidos (opcional) | `nivel_velocidad`, `nivel_flexibilidad`, `nivel_fuerza`, `nivel_resistencia` |

Descarga la plantilla desde la barra lateral de la app. Si hay columna de nivel, se usa en lugar de la prueba numérica.

## Notas
- Los datos de demostración son **sintéticos**; no sirven para resultados de la tesis.
- Todo el preprocesamiento se ajusta solo con los datos de entrenamiento (sin fuga de información).
- Precision, recall, F1 y ROC-AUC son macro-promedio de las clases (ROC uno-contra-resto), calculadas sobre el conjunto de test.
