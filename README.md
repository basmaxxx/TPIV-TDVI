# TD6 - TP4: caja autónoma

Abrir **`TP4_Caja_Autonoma.ipynb`** y ejecutar sus celdas en orden. Sigue el formato de las prácticas, especialmente la 17 para transfer learning y la 20 para YOLO26 y tracking.

Está implementado el código para validar el dataset, guardar el baseline COCO, entrenar por feature extraction y full fine-tuning, comparar validación, evaluar test, mostrar aciertos y fallos y contar productos en video. Faltan el dataset y el video propios y la ejecución de los experimentos. Los hiperparámetros iniciales todavía no están optimizados.

## Preparación en Windows

Desde esta carpeta:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install ipykernel
```

Abrir el notebook en VS Code y seleccionar el kernel de `.venv`. También puede usarse Jupyter o Colab con el repositorio completo. Se recomienda un entorno de Python compatible con las versiones disponibles de PyTorch y torchvision; si una instalación falla por no haber wheels para la versión de Python elegida, usar un entorno de Python 3.12. La primera carga del modelo necesita Internet para descargar los pesos. `workers=0` evita procesos adicionales de carga en Windows.

## Incorporar el dataset

```powershell
Copy-Item configs/dataset.example.json configs/dataset.json
```

Editar `configs/dataset.json`: poner los nombres reales de 5 a 10 productos en el orden de los IDs de YOLO y la ruta al dataset exportado. `path` es relativo al JSON; los tres splits son relativos a `path`. Por defecto se espera `data/productos/images/{train,val,test}` y `data/productos/labels/{train,val,test}`. También se admiten rutas como `train/images` y `train/labels` mediante la configuración. No hace falta descargar ningún dataset ajeno.

Cada imagen necesita un `.txt` de anotaciones con el mismo nombre base. Un archivo vacío indica un negativo confirmado. La validación rechaza clases fuera de rango, cajas inválidas, faltantes y fotos idénticas entre splits, incluso si cambia el formato de imagen. Las fotos casi iguales deben revisarse manualmente. Separar las capturas por sesión y reservar test antes de aumentar datos.

El notebook escribe el YAML que necesita Ultralytics y conserva una auditoría del contenido y la distribución por clase.

## Ejecutar los experimentos

La configuración común está en `configs/experiment.json`. Se usan YOLO26n, semilla 22, imágenes de 640, batch 8 y hasta 50 épocas. Cada ejecución se guarda en una carpeta nueva bajo `outputs/`.

| Etapa | Salida principal |
| --- | --- |
| Validación del dataset | `dataset_audit.json`, YAML con rutas absolutas |
| Baseline sin adaptación | Predicciones COCO y ejemplos visuales |
| Feature extraction | Solo módulo final entrenable, pesos, curvas y auditoría de parámetros |
| Full fine-tuning | Red completa con learning rate menor, pesos y curvas |
| Evaluación | mAP50, mAP50-95, precisión/recall/F1 a umbral fijo, conteo y carritos correctos |
| Tracking | Video anotado, trayectorias, observaciones CSV y eventos de conteo |

Cada entrenamiento empieza desde los mismos pesos preentrenados. `experimento.json` registra versiones, configuración, fingerprint del dataset y hash del mejor checkpoint. La adaptación de clases la realiza Ultralytics durante `train`. El baseline conserva las clases originales de COCO y se analiza cualitativamente, sin equiparar índices de clases diferentes.

Elegir modelo e hiperparámetros con validación. La evaluación final se activa explícitamente con `EVALUAR_TEST = True`. El tracking se activa con `EJECUTAR_TRACKING = True` después de incorporar el video propio y configurar la línea de paso. El tracker se indica expresamente: `botsort.yaml` o `bytetrack.yaml`.

Si se quieren métricas monetarias, copiar `configs/prices.example.json` como `configs/prices.json`, completar los nombres y los importes reales **en centavos** y asignar esa ruta a `PRECIOS` en el notebook. Los ejemplos son ficticios. El conteo en video es simulado; deduplicar por ID no resuelve los cambios de identidad del tracker y requiere revisión visual.

## Informe y comprobación del código

`INFORME.md` contiene la metodología y las secciones que deben completarse con evidencia real. Agregar los integrantes, el enlace al dataset, ejemplos, métricas y conclusiones después de ejecutar los experimentos.

```powershell
python -m unittest discover -s tests -v
```

Estas pruebas usan imágenes mínimas temporales para verificar validación, métricas y conteo; no constituyen una medición del modelo. La integración real con Ultralytics, los pesos y el video debe ejecutarse en un entorno con las dependencias y los datos propios.

Referencias de API: [entrenamiento](https://docs.ultralytics.com/modes/train/), [validación](https://docs.ultralytics.com/modes/val/), [tracking](https://docs.ultralytics.com/modes/track/) y [formato de dataset](https://docs.ultralytics.com/datasets/detect/). Las correspondencias con los materiales locales están en `docs/referencias_clases.md`.
