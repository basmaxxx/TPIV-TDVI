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
| Feature extraction, backbone congelado | 1.172.788 | 0,0003 | 50 | 1,9 | 0,499 | 0,474 |
| Feature extraction, backbone congelado | 1.172.788 | 0,001 | 50 | 1,9 | 0,703 | 0,616 |
| Feature extraction, backbone congelado | 1.172.788 | 0,003 | 43 | 1,6 | 0,728 | 0,589 |
| Feature extraction, backbone congelado | 1.172.788 | 0,01 | 50 | 1,9 | 0,521 | 0,306 |
| Backbone congelado + cosine annealing | 1.172.788 | 0,001 | 50 | 1,9 | 0,693 | 0,627 |
| Backbone congelado + rotaciones | 1.172.788 | 0,001 | 43 | 1,6 | 0,569 | 0,468 |
| Primeras 5 capas congeladas | 2.463.412 | 0,001 | 49 | 2,0 | 0,823 | 0,749 |
| Primeras 6 capas congeladas | 2.315.700 | 0,001 | 50 | 2,0 | 0,903 | 0,821 |
| Primeras 8 capas congeladas | 1.933.236 | 0,001 | 50 | 2,0 | 0,819 | 0,717 |
| Primeras 10 capas congeladas | 1.422.516 | 0,001 | 50 | 1,9 | 0,720 | 0,649 |
| Full fine-tuning desde COCO | 2.538.260 | 0,0001 | 100 | 4,2 | 0,559 | 0,490 |
| Full fine-tuning en dos etapas | 2.538.260 | 0,0001 | 16 | 0,7 | 0,834 | 0,750 |

- Qué capas congelar: en feature extraction probamos congelar todo salvo el módulo final Detect y congelar solo el backbone (capas 0 a 10), entrenando el cuello y Detect. Congelar solo el backbone subió el mAP50-95 de 0,369 a 0,616: el backbone conserva las características generales aprendidas en COCO y el cuello aprende a combinarlas para reconocer cada envase.
- Tasa de aprendizaje: la búsqueda en grilla dio 0,001 como la mejor. Con 0,0003 aprende demasiado lento, con 0,003 deja de mejorar en la época 28 y con 0,01 los pasos son demasiado grandes.
- Scheduler y augmentation: cosine annealing dio 0,627 frente a 0,616, una diferencia que con 11 imágenes de validación no es confiable, así que seguimos sin él. Las rotaciones bajaron el resultado a 0,468, porque las cajas rotadas quedan más grandes que el producto y en nuestras fotos los productos ya aparecen girados.
- Cuántas capas del backbone congelar: congelar solo las primeras 6 capas fue la mejora más grande (0,821 frente a 0,616 con el backbone completo), porque los últimos bloques del backbone también se adaptan a los logos y envases. Congelar 5, 8 o 10 capas dio peor resultado.
- Full fine-tuning desde COCO: con una tasa de aprendizaje de 0,0001 sube de forma sostenida durante las 100 épocas, pero llega solo a 0,490 y queda lejos de feature extraction.
- Full fine-tuning en dos etapas: partimos de los pesos del mejor feature extraction (0,821), pero al descongelar toda la red el resultado bajó desde la primera época (0,750) y siguió cayendo hasta cerca de 0,55, por lo que el early stopping lo detuvo en la época 16. Creemos que influye Batch Normalization, que al descongelarse actualiza las estadísticas de COCO con lotes de solo 8 imágenes.

Elegimos el feature extraction con las primeras 6 capas congeladas. Como comparamos trece configuraciones con las mismas 11 imágenes de validación, su resultado en validación probablemente sobrestima el rendimiento real.

## Resultados en test

| Modelo | mAP50 | mAP50-95 | Precisión | Recall | F1 | Carritos correctos | Unidades sin cobrar | Unidades cobradas de más |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Primeras 6 capas congeladas | 0,816 | 0,752 | 0,80 | 0,88 | 0,83 | 5 de 11 | 5 | 9 |

Precisión, recall y las métricas de carrito usan confianza 0,25 e IoU 0,5. Un carrito es correcto cuando el modelo cuenta exactamente las unidades de cada producto.

El modelo acierta 35 de los 40 productos de test. Taragüí, Nobleza Gaucha, queso 4 quesos y pomarola Arcor tienen AP50 de 1,00; el Taragüí vainilla, con AP50 de 0,17, es el caso más difícil. Los errores que quedan son:

- Variantes parecidas: en foto_55 La Tranquera se predice como Taragüí (0,85), en foto_66 el Taragüí vainilla como Taragüí tradicional (0,37) y en foto_94 una lata de arvejas como garbanzos (0,92).
- Cajas de más sobre productos ya detectados: en foto_88 una de queso mozzarella (0,51) y otra de pomarola Arcor (0,42), en foto_74 dos de pomarola Knorr de baja confianza sobre las bolsas de queso y en foto_94 una de queso mozzarella sobre el 4 quesos.
- Oclusiones fuertes: en foto_84 la lata de arvejas y La Tranquera, casi tapadas por otros productos, no se detectan.

Los cinco carritos correctos tienen dos o tres productos; ninguna escena de cinco o más productos se cobró exactamente. Seis de las nueve cajas de más tienen confianza menor a 0,5, por lo que un umbral más alto reduciría los cobros de más a costa de perder algunos productos.

## Tracking

El video video_cinta.mp4 dura 12 segundos (354 cuadros de 464x832 a 30 cuadros por segundo) y muestra nueve productos que se desplazan de izquierda a derecha, superponiéndose entre sí. Acoplamos el modelo elegido al tracker BoT-SORT de Ultralytics y contamos cada ID una sola vez cuando el centro de su caja cruza una línea vertical en el centro del cuadro. La clase de cada ID es la más votada en todos sus cuadros. El notebook genera el video anotado en runs/tracking.mp4.

| Productos en el video | Cobrados | Cobrados correctamente | IDs asignados |
|---:|---:|---:|---:|
| 9 | 11 | 6 | 27 |

- Correctos: Taragüí, Nobleza Gaucha, arvejas, queso 4 quesos, queso mozzarella y parmesano y pomarola Arcor. Varios conservan el mismo ID durante más de 100 cuadros mientras se superponen con otros productos.
- Clase equivocada: La Tranquera se cobró como Taragüí (91 de 105 votos), los garbanzos como arvejas (58 de 114) y la pomarola Knorr, vista de espaldas, como queso 4 quesos. Son los mismos errores entre variantes que aparecen en test.
- Cobros de más: dos detecciones falsas cruzan la línea y se cobran, una caja de pomarola Arcor sobre la bolsa de 4 quesos (23 cuadros) y una de Nobleza Gaucha de 4 cuadros.

De los 27 IDs, ocho siguen a un producto durante toda su pasada y los otros 19 duran menos de 35 cuadros. Gracias a contar cada ID una sola vez al cruzar la línea, ningún producto se cobró dos veces por cambiar de ID. Los problemas vienen sobre todo del detector; además, el video está más oscuro que las fotos del dataset. Exigir un mínimo de cuadros antes de cobrar un ID habría evitado uno de los cobros de más.

## Conclusiones

Transfer learning permite pasar de clases genéricas a reconocer la marca y la variante de cada producto con un dataset propio de 94 fotos. La decisión que más mejoró el modelo fue qué capas congelar: congelar solo el backbone mejoró mucho respecto de entrenar solo Detect, y congelar solo sus primeras 6 capas mejoró todavía más. La búsqueda de la tasa de aprendizaje confirmó 0,001, mientras que cosine annealing, las rotaciones y el full fine-tuning no mejoraron.

El modelo final alcanza un mAP50 de 0,816 y un mAP50-95 de 0,752 en test, pero todavía no alcanza para una caja autónoma: 5 de los 11 carritos se cobraron exactamente, todos con dos o tres productos, y en el video cobró 11 productos de 9, con 6 correctos. Los errores se concentran en las variantes parecidas y en las escenas con oclusiones fuertes. Como test tiene solo 11 imágenes y 40 objetos, cada error cambia mucho las métricas. Lo primero que mejoraríamos es el dataset, con más fotos de las variantes que se confunden fotografiadas juntas, más ejemplos del Taragüí vainilla y más escenas con oclusiones y con la iluminación de la cinta.
