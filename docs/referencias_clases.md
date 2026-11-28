# Referencias de sintaxis de las prácticas

Carpeta consultada: `C:\Users\elbas\Documents\Ditella\Sexto-Semestre\TD6\Practicas`.

Se revisó el código y la organización de los notebooks disponibles, sin modificar los materiales originales. Se conserva su estilo de trabajo: imports explícitos, variables como `model`, `device`, `DATASET` y `BEST`, comentarios en español, pasos en celdas y funciones auxiliares para tareas repetidas.

| Material | Aplicación en el TP |
| --- | --- |
| Prácticas 1 y 2, consignas y resoluciones de vuelos | Celdas de carga, exploración y tablas con pandas |
| Práctica 3 y copia de su taller en práctica 4 | Funciones auxiliares de evaluación, exploración y separación entre validación y test |
| Práctica 4, clasificación y métricas | Precisión, recall, F1, falsos positivos y falsos negativos relacionados con el problema |
| Práctica 5, árboles | Comparación en validación antes de evaluar test |
| Práctica 7, hiperparámetros | Guardar configuraciones y seleccionar parámetros con validación |
| Práctica 16, CNNs | `torch.manual_seed`, elección de `device`, funciones auxiliares y curvas |
| Práctica 17, taller y versión resuelta de VGG16 | Dos modelos independientes desde pesos preentrenados; congelamiento y learning rate menor para full fine-tuning |
| Práctica 18, autoencoder y taller para completar | Etapas explícitas de entrenamiento/evaluación y visualización de ejemplos |
| Práctica 19, filtros, saliency maps y Grad-CAM | Inspección visual de predicciones y uso de modelos en evaluación; no se agrega Grad-CAM porque no lo requiere la consigna |
| Práctica 20, taller de YOLO y versión de tracking para completar | `YOLO("yolo26n.pt")`, `model.train`, `model.val`, `model.trainer.save_dir`, `best.pt`, `model.track`, generador por frame, OpenCV y reproducción del video |

Las funciones de soporte en `tp4/` agregan validación de anotaciones, trazabilidad, métricas de negocio y conteo por línea. El notebook mantiene visibles las llamadas principales a YOLO. La pérdida y el ciclo de entrenamiento de detección los gestiona Ultralytics, como en la práctica 20; no se reemplazan por la pérdida de clasificación de VGG16.

Las prácticas 6 y 21 aparecen como material de diapositivas en esta carpeta; no se usan como fuente de sintaxis de notebook. La consigna del TP es la referencia para los requisitos de la entrega.
