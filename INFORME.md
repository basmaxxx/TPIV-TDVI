# TP4 - Caja autónoma de supermercado

Integrantes: [completar]

Dataset anotado: https://app.roboflow.com/agustins-workspace-m1naf/tp4-caja-autonoma-productos/2

El código y los resultados están en tp4.ipynb, el dataset en formato YOLO en la carpeta dataset y el video de la cinta en video_cinta.mp4. El notebook se ejecutó en Google Colab con una GPU Tesla T4.

## Dataset

Elegimos diez productos: mate cocido Taragüí, mate cocido Taragüí vainilla y miel, mate cocido Nobleza Gaucha, mate cocido La Tranquera, arvejas La Campagnola, garbanzos La Campagnola, queso rallado Finlandia Chef 4 quesos, queso rallado Finlandia Chef mozzarella y parmesano, salsa pomarola Knorr y salsa pomarola Arcor. Incluimos variantes muy parecidas: cuatro cajas de mate cocido, dos de ellas de la misma marca, dos latas de la misma marca que solo cambian el contenido, dos bolsas de queso de la misma marca y dos salsas del mismo tipo.

Tomamos 94 fotos sobre un fondo negro, simulando la cinta de la caja. Las primeras 40 muestran cada producto por separado, rotado, acostado, de frente, de espaldas y visto desde arriba; el resto son escenas con dos a nueve productos, con superposiciones y oclusiones parciales. Anotamos 225 cajas: las marcamos de forma aproximada, las ajustamos al borde del producto con SAM 2 y revisamos todas a mano. Cuando una lata aparece vista desde arriba solo se ve la tapa, que es igual en las dos latas; en esos casos la asignamos según la foto anterior de la misma secuencia y dejamos esas fotos en entrenamiento.

Separamos las particiones por escena. Las fotos de un solo producto van a entrenamiento, y validación y test contienen escenas con varios productos, elegidas para que cada producto aparezca en los tres conjuntos.

| Partición | Imágenes | Objetos |
|---|---:|---:|
| Entrenamiento | 72 | 145 |
| Validación | 11 | 40 |
| Test | 11 | 40 |

El producto con menos ejemplos es el mate cocido Taragüí vainilla: 3 en entrenamiento, 1 en validación y 1 en test.

## Línea de base

YOLO26n preentrenado en COCO localizó 41 de los 225 productos con IoU de al menos 0,5, siempre con clases genéricas: 33 de esas 41 localizaciones son book. Las latas casi no se detectan (las arvejas 3 de 28 veces, como book, y los garbanzos 3 de 23, como cup) y el queso 4 quesos no se detecta nunca. El modelo no distingue marcas ni variantes, por lo que no sirve para cobrar.

## Transfer learning

Todas las decisiones las tomamos con el mAP50-95 de validación, sin mirar test.

| Entrenamiento | Parámetros entrenables | Learning rate | Épocas | Minutos | mAP50 val | mAP50-95 val |
|---|---:|---:|---:|---:|---:|---:|
| Feature extraction, solo Detect | 275.636 | 0,001 | 50 | 1,8 | 0,398 | 0,369 |
| Feature extraction, backbone congelado | 1.172.788 | 0,0003 | 50 | 2,0 | 0,499 | 0,474 |
| Feature extraction, backbone congelado | 1.172.788 | 0,001 | 50 | 2,0 | 0,703 | 0,616 |
| Feature extraction, backbone congelado | 1.172.788 | 0,003 | 43 | 1,7 | 0,728 | 0,589 |
| Feature extraction, backbone congelado | 1.172.788 | 0,01 | 50 | 1,9 | 0,521 | 0,306 |
| Backbone congelado + cosine annealing | 1.172.788 | 0,001 | 50 | 1,9 | 0,693 | 0,627 |
| Backbone congelado + rotaciones | 1.172.788 | 0,001 | 43 | 1,6 | 0,569 | 0,468 |
| Primeras 5 capas congeladas | 2.463.412 | 0,001 | 49 | 2,0 | 0,823 | 0,749 |
| Primeras 6 capas congeladas | 2.315.700 | 0,001 | 50 | 2,0 | 0,903 | 0,821 |
| Primeras 8 capas congeladas | 1.933.236 | 0,001 | 50 | 2,0 | 0,819 | 0,717 |
| Primeras 10 capas congeladas | 1.422.516 | 0,001 | 50 | 2,0 | 0,720 | 0,649 |
| Primeras 6 capas congeladas, hasta 100 épocas | 2.315.700 | 0,001 | 100 | 4,1 | 0,943 | 0,875 |
| Full fine-tuning desde COCO | 2.538.260 | 0,0001 | 100 | 4,3 | 0,559 | 0,490 |
| Full fine-tuning en dos etapas | 2.538.260 | 0,0001 | 16 | 0,7 | 0,933 | 0,856 |
| Full fine-tuning en dos etapas, Batch Normalization fija | 2.538.260 | 0,0001 | 17 | 0,8 | 0,943 | 0,875 |

- Qué capas congelar: en feature extraction probamos congelar todo salvo el módulo final Detect y congelar solo el backbone (capas 0 a 10), entrenando el cuello y Detect. Congelar solo el backbone subió el mAP50-95 de 0,369 a 0,616: el backbone conserva las características generales aprendidas en COCO y el cuello aprende a combinarlas para reconocer cada envase.
- Tasa de aprendizaje: la búsqueda en grilla dio 0,001 como la mejor. Con 0,0003 aprende demasiado lento, con 0,003 deja de mejorar en la época 28 y con 0,01 los pasos son demasiado grandes.
- Scheduler y augmentation: cosine annealing dio 0,627 frente a 0,616, una diferencia que con 11 imágenes de validación no es confiable, así que seguimos sin él. Las rotaciones bajaron el resultado a 0,468, porque las cajas rotadas quedan más grandes que el producto y en nuestras fotos los productos ya aparecen girados.
- Cuántas capas del backbone congelar: congelar solo las primeras 6 capas fue una de las mejoras más grandes (0,821 frente a 0,616 con el backbone completo), porque los últimos bloques del backbone también se adaptan a los logos y envases. Congelar 5, 8 o 10 capas dio peor resultado.
- Full fine-tuning desde COCO: con una tasa de aprendizaje de 0,0001 sube de forma sostenida durante las 100 épocas, pero llega solo a 0,490 y queda lejos de feature extraction.
- Entrenamiento más largo: con 6 capas congeladas el mejor valor aparecía en la época 47 de 50, así que el modelo todavía estaba aprendiendo. Con hasta 100 épocas el mAP50-95 subió de 0,821 a 0,875 (mejor época 84) y el recall de validación de 0,735 a 0,904. Además, con más épocas la tasa de aprendizaje baja más despacio, porque Ultralytics la reduce de forma lineal a lo largo de todo el entrenamiento.
- Full fine-tuning en dos etapas: partimos del mejor feature extraction (0,875) y descongelamos toda la red. Si Batch Normalization actualiza sus estadísticas con nuestros lotes de 8 imágenes, el resultado cae desde la primera época (0,856) hasta cerca de 0,63. Con las estadísticas fijas la caída es mucho menor, hasta cerca de 0,78, y el modelo vuelve a 0,873, pero no supera el punto de partida. Esto confirma que la caída fuerte venía de Batch Normalization.

Además probamos, sin incluirlo en el notebook, otras variantes sobre la configuración de 6 capas, y todas dieron peor en validación:
- tasas de aprendizaje de 0,0005 y 0,002;
- congelar 7 capas;
- más aumento de brillo;
- imágenes de 960 píxeles;
- una segunda etapa con tasa de aprendizaje de 0,00001, que cae igual que con 0,0001.

Elegimos el feature extraction con las primeras 6 capas congeladas y entrenamiento largo: la segunda etapa con Batch Normalization fija empata con él y es más compleja. Como comparamos quince entrenamientos con las mismas 11 imágenes de validación, su resultado en validación probablemente sobrestima el rendimiento real.

## Resultados en test

| Modelo | mAP50 | mAP50-95 | Precisión | Recall | F1 | Carritos correctos | Unidades sin cobrar | Unidades cobradas de más |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Primeras 6 capas congeladas, hasta 100 épocas | 0,991 | 0,913 | 0,97 | 0,93 | 0,95 | 9 de 11 | 3 | 1 |

Precisión, recall y las métricas de carrito usan confianza 0,25 e IoU 0,5. Un carrito es correcto cuando el modelo cuenta exactamente las unidades de cada producto.

El modelo acierta 37 de los 40 productos de test y todos los productos tienen AP50 de al menos 0,94, incluido el Taragüí vainilla, el de menos ejemplos. Cobra exactamente 9 de los 11 carritos, incluidas las escenas de 8 y 9 productos. Test da más alto que validación (0,875 de mAP50-95) porque cada conjunto tiene solo 11 imágenes y en esta partición las escenas de validación resultaron más difíciles, no porque el modelo funcione mejor con imágenes nuevas. Los errores que quedan son:

- Oclusiones fuertes: en foto_84, una escena de cinco productos superpuestos, la lata de arvejas, la pomarola Knorr y La Tranquera, en parte tapadas, no se detectan.
- Variantes de mate cocido: en foto_55 el modelo detecta bien las dos cajas, pero sobre La Tranquera agrega una segunda caja de Taragüí vainilla con confianza baja (0,44), lo que suma un cobro de más.

## Tracking

El video video_cinta.mp4 dura 12 segundos (354 cuadros de 464x832 a 30 cuadros por segundo) y muestra nueve productos que se desplazan de izquierda a derecha, superponiéndose entre sí. Acoplamos el modelo elegido al tracker BoT-SORT de Ultralytics y contamos cada ID una sola vez cuando el centro de su caja cruza una línea vertical en el centro del cuadro. La clase de cada ID es la más votada en todos sus cuadros. El notebook genera el video anotado en runs/tracking.mp4.

Para no cobrar cajas que aparecen solo por un instante, exigimos que un ID se haya visto en al menos 10 cuadros, un tercio de segundo, antes de contarlo.

| Productos en el video | Cobrados | Cobrados correctamente | IDs asignados |
|---:|---:|---:|---:|
| 9 | 10 | 7 | 27 |

- Correctos: Taragüí, Nobleza Gaucha, arvejas, garbanzos, queso 4 quesos, queso mozzarella y parmesano y pomarola Arcor. Varios conservan el mismo ID durante más de 100 cuadros mientras se superponen con otros productos; el queso 4 quesos mantiene un único ID en 168 cuadros, todos con la clase correcta.
- Sin cobrar: La Tranquera pasa superpuesta con la caja de Taragüí y el tracker la divide en tres IDs; el que cruza la línea llevaba solo 4 cuadros.
- Clase equivocada: la pomarola Knorr vista de espaldas se cobró como Taragüí (65 de 107 cuadros).
- Cobro de más: una segunda caja sobre la bolsa de queso 4 quesos cruza la línea con 10 cuadros, justo el mínimo.

La regla del mínimo de cuadros evitó dos cobros equivocados: una caja duplicada sobre el queso mozzarella, que cruzó con 7 cuadros, y uno de los IDs de La Tranquera, que se habría cobrado como Taragüí vainilla. Ningún producto real se cobró dos veces por cambiar de ID. Los problemas vienen sobre todo del detector; además, el video está más oscuro que las fotos del dataset.

## Conclusiones

Transfer learning permite pasar de clases genéricas a reconocer la marca y la variante de cada producto con un dataset propio de 94 fotos. Las decisiones que más mejoraron el modelo fueron qué capas congelar y cuánto entrenar: congelar solo el backbone mejoró mucho respecto de entrenar solo Detect, congelar solo sus primeras 6 capas mejoró todavía más, y entrenar esa configuración hasta 100 épocas llevó el mAP50-95 de validación de 0,821 a 0,875. La búsqueda de la tasa de aprendizaje confirmó 0,001, mientras que cosine annealing, las rotaciones y el full fine-tuning no mejoraron. En la segunda etapa, fijar las estadísticas de Batch Normalization evitó la caída al descongelar toda la red, pero no superó a feature extraction.

El modelo final alcanza un mAP50 de 0,991 y un mAP50-95 de 0,913 en test, con precisión de 0,97 y recall de 0,93, y cobra exactamente 9 de los 11 carritos. En el video cobró 10 productos de 9, 7 de ellos correctos. Los errores que quedan aparecen con oclusiones fuertes, con un producto visto de espaldas y en una duda entre dos variantes de mate cocido. Como test tiene solo 11 imágenes y 40 objetos, cada error cambia mucho las métricas. Lo primero que mejoraríamos es el dataset, con más escenas con oclusiones, más productos vistos de espaldas y fotos con la iluminación de la cinta.
