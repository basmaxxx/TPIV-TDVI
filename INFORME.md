# TP4 - Caja autónoma de supermercado

Estado: implementación preparada. Pendientes el dataset propio, el video, los entrenamientos y los resultados reales.

Integrantes: **[completar los tres nombres]**. Dataset anotado: **[agregar enlace accesible]**.

## Problema y datos

El objetivo es detectar productos y distinguir su marca y variante para simular el registro de una compra. Cada producto se identifica mediante una clase específica y una caja delimitadora. La cámara debe observar una disposición similar a una cinta de supermercado.

Completar la lista de 5 a 10 productos, el procedimiento de captura, la herramienta de anotación y las cantidades de imágenes y objetos por clase. `dataset_audit.json` genera las cantidades una vez incorporados los datos.

Separar train, validación y test por sesión de captura o secuencia de video antes de generar aumentos. No repartir frames vecinos entre conjuntos. Incluir rotaciones, cambios de iluminación, deformaciones leves y oclusiones parciales. Eliminar fotos repetidas y revisar las anotaciones; el control automático de duplicados no detecta todas las imágenes similares.

## Baseline sin adaptación

Se utiliza YOLO26n preentrenado en COCO, como en la práctica 20. Se guardan sus predicciones originales y ejemplos visuales sobre validación. Sus clases genéricas se analizan cualitativamente: sus índices no corresponden a las clases específicas de nuestros productos y no deben compararse como si fueran los mismos IDs.

**Pendiente:** describir qué productos localiza, qué clases genéricas asigna y qué marcas o variantes no distingue. Incluir ejemplos reales; no afirmar resultados antes de ejecutar el baseline.

## Transfer learning

Se comparan dos modelos nuevos inicializados desde los mismos pesos preentrenados, siguiendo la práctica 17:

| Enfoque | Parámetros que se ajustan | Learning rate inicial |
| --- | --- | --- |
| Feature extraction | Solo el módulo final de detección; extractor y capas intermedias congelados | 0,001 |
| Full fine-tuning | Toda la red, salvo parámetros fijos internos de la arquitectura | 0,0001 |

Ultralytics adapta la salida de detección al número de clases indicado por el dataset. Se congela con `freeze` y se revisa qué parámetros quedaron entrenables. En feature extraction también se mantienen fijas las estadísticas BatchNorm del extractor.

Los valores iniciales están en `configs/experiment.json`: 50 épocas máximas, tamaño 640, batch 8, semilla 22 y AdamW. Se mantienen iguales la partición, los aumentos y el presupuesto máximo de épocas. Se selecciona el mejor checkpoint por validación. El early stopping puede producir diferentes cantidades efectivas de épocas, que deben informarse junto con el tiempo de entrenamiento.

Son puntos de partida para experimentar. Optimizar learning rate, épocas, resolución, aumentos y umbral usando exclusivamente validación. Si se vuelve a entrenar, registrar otra ejecución y conservar la anterior. `experimento.json`, `parametros.json`, `args.yaml` y `results.csv` documentan cada entrenamiento.

## Evaluación espacial y de negocio

Ultralytics calcula mAP50 y mAP50-95 usando confianza mínima 0,001 para conservar la curva de precisión y recall. Las métricas operativas se calculan por separado al umbral configurado, inicialmente 0,25. El emparejamiento usa misma clase, IoU mínimo 0,5 y asignación uno a uno por confianza.

Se reportan precisión, recall, F1, falsos positivos y falsos negativos. Para negocio, se comparan cantidades por producto en cada imagen: proporción de carritos exactamente correctos, unidades faltantes y sobrantes y error absoluto de conteo. Un carrito puede tener cantidades correctas con localizaciones incorrectas; por eso ambas familias de métricas se informan juntas.

Con un catálogo real opcional en centavos se calcula el error absoluto del total simulado. Los precios de ejemplo son ficticios y deben reemplazarse. Una imagen representa un carrito independiente; esta evaluación no suma detecciones de frames sucesivos.

**Resultados pendientes:** incorporar la tabla generada por el notebook y las curvas de `results.png`. Elegir enfoque y umbral usando validación, luego evaluar el modelo seleccionado sobre test una vez fijadas esas decisiones. Conservar y reportar también el test de ambos enfoques si se decide compararlos al cierre, sin usarlo para nuevos ajustes.

## Aciertos y fallos

Los ejemplos incluyen cajas reales en verde y predicciones en naranja. El notebook guarda imágenes con pocos y muchos errores. Revisar cada caso y distinguir confusión de variantes, localización incorrecta, falso positivo y producto no detectado. Relacionar los fallos con iluminación, tamaño, deformación u oclusión cuando las imágenes lo respalden.

**Pendiente:** incluir al menos ejemplos reales de aciertos y fallos y explicar sus causas posibles, sin inferirlas solamente a partir de una métrica agregada.

## Anexo experimental: tracking

Se procesa un video propio con BoT-SORT o ByteTrack indicado explícitamente, como en la práctica 20. Se guardan las cajas, IDs, trayectorias, observaciones por frame y eventos al cruzar una línea. Cada ID se cuenta una vez tras al menos tres observaciones y un cruce en el sentido configurado. La clase del evento se decide acumulando evidencia del ID hasta el cruce.

Esto simula el conteo y el total; no realiza cobros. Un objeto que recibe otro ID puede duplicarse, y un ID incorrectamente compartido puede perder un producto. No se garantiza identidad física solo por deduplicar IDs. Revisar manualmente continuidad, oclusiones, cambios de ID, productos perdidos y duplicados. El video del taller puede servir para revisar la mecánica; la evaluación del TP requiere los productos propios.

**Pendiente:** agregar enlace al video propio, conteo manual de referencia, conteo del sistema, capturas y análisis cualitativo. La comparación entre ambos trackers es opcional.

## Conclusiones

**Pendiente de los experimentos:** indicar cuál enfoque funciona mejor y con qué evidencia, el costo de los errores para una caja autónoma, las limitaciones de la muestra y qué mejora priorizar. No se dispone todavía de métricas para sostener una conclusión empírica.
