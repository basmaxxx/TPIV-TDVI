# TP4 - Caja autónoma de supermercado

Integrantes: Alonso, Maia; Arrieta Franco; Basmagi, Agustin

Dataset anotado: https://app.roboflow.com/agustins-workspace-m1naf/tp4-caja-autonoma-productos/4

El código y los resultados están en tp4.ipynb, el dataset en formato YOLO en la carpeta dataset, el video de la cinta en video_cinta.mp4 y el video anotado con el tracking en video_tracking.mp4. El notebook se ejecutó en Google Colab con una GPU Tesla T4.

## Dataset

Elegimos nueve productos: mate cocido Taragüí, mate cocido Nobleza Gaucha, mate cocido La Tranquera, arvejas La Campagnola, garbanzos La Campagnola, queso rallado Finlandia Chef 4 quesos, queso rallado Finlandia Chef mozzarella y parmesano, salsa pomarola Knorr y salsa pomarola Arcor. Incluimos variantes muy parecidas: tres cajas de mate cocido de distintas marcas, dos latas de la misma marca que solo cambian el contenido, dos bolsas de queso de la misma marca y dos salsas del mismo tipo.

Tomamos 94 fotos sobre un fondo negro, simulando la cinta de la caja. Las primeras 40 muestran cada producto por separado, rotado, acostado, de frente, de espaldas y visto desde arriba; el resto son escenas con dos a nueve productos, con superposiciones y oclusiones parciales. Anotamos 225 cajas: las marcamos de forma aproximada, las ajustamos al borde del producto con SAM 2 y revisamos todas a mano. Cuando una lata aparece vista desde arriba solo se ve la tapa, que es igual en las dos latas, y la imagen no permite saber si son arvejas o garbanzos. En esos casos no asumimos ningún producto: anotamos la caja con una clase genérica, lata. Son 15 cajas, 13 en entrenamiento y 2 en validación; en test todas las latas muestran al menos parte de su etiqueta, por lo que esta clase no se evalúa en test. El modelo queda con diez clases: los nueve productos y lata.

En una implementación real, la clase lata no debería cobrarse como ningún producto. Lo razonable sería que genere un aviso en la caja para que el cliente o el cajero dé vuelta la lata, y que el sistema la cobre recién cuando pueda ver la etiqueta y reconocer cuál es. Así se evita cobrar un producto equivocado por adivinar.

Separamos las particiones por escena. Las fotos de un solo producto van a entrenamiento, y validación y test contienen escenas con varios productos, elegidas para que cada producto aparezca en los tres conjuntos.

| Partición | Imágenes | Objetos |
|---|---:|---:|
| Entrenamiento | 72 | 145 |
| Validación | 11 | 40 |
| Test | 11 | 40 |

El producto con menos ejemplos es el queso mozzarella y parmesano: 9 en entrenamiento, 2 en validación y 2 en test. Los garbanzos quedan con 11, 1 y 3, porque varias de sus fotos vistas desde arriba pasaron a la clase lata.

## Línea de base

YOLO26n preentrenado en COCO localizó 41 de los 225 productos con IoU de al menos 0,5, siempre con clases genéricas: 33 de esas 41 localizaciones son book. Para este conteo cada predicción del modelo puede corresponder como máximo a un producto real: armamos los pares de caja real y predicción con IoU de al menos 0,5 y los asignamos de mayor a menor IoU, sin repetir ninguna de las dos. Dos predicciones distintas cuentan como dos detecciones aunque tengan la misma clase genérica. Las latas casi no se detectan (las arvejas 3 de 21 veces, como book; los garbanzos 2 de 15 y las latas vistas desde arriba 1 de 15, como cup) y el queso 4 quesos no se detecta nunca. El modelo no distingue marcas ni variantes, por lo que no sirve para cobrar.

## Transfer learning

Todas las decisiones las tomamos con el mAP50-95 de validación, sin mirar test.

| Entrenamiento | Parámetros entrenables | Learning rate | Épocas | Minutos | mAP50 val | mAP50-95 val |
|---|---:|---:|---:|---:|---:|---:|
| Feature extraction, solo Detect | 275.636 | 0,001 | 50 | 1,7 | 0,451 | 0,422 |
| Feature extraction, backbone congelado | 1.172.788 | 0,0003 | 50 | 1,9 | 0,537 | 0,509 |
| Feature extraction, backbone congelado | 1.172.788 | 0,001 | 50 | 1,9 | 0,712 | 0,636 |
| Feature extraction, backbone congelado | 1.172.788 | 0,003 | 50 | 1,9 | 0,752 | 0,637 |
| Feature extraction, backbone congelado | 1.172.788 | 0,01 | 18 | 0,7 | 0,098 | 0,089 |
| Backbone congelado + cosine annealing | 1.172.788 | 0,003 | 50 | 1,9 | 0,788 | 0,688 |
| Backbone congelado + rotaciones | 1.172.788 | 0,003 | 50 | 1,9 | 0,799 | 0,603 |
| Primeras 5 capas congeladas | 2.463.412 | 0,003 | 50 | 2,0 | 0,841 | 0,701 |
| Primeras 6 capas congeladas | 2.315.700 | 0,003 | 50 | 2,0 | 0,805 | 0,678 |
| Primeras 8 capas congeladas | 1.933.236 | 0,003 | 50 | 2,0 | 0,897 | 0,741 |
| Primeras 10 capas congeladas | 1.422.516 | 0,003 | 50 | 1,9 | 0,825 | 0,700 |
| Primeras 8 capas congeladas, hasta 100 épocas | 1.933.236 | 0,003 | 86 | 3,4 | 0,957 | 0,820 |
| Full fine-tuning desde COCO | 2.538.260 | 0,0001 | 100 | 4,3 | 0,694 | 0,657 |
| Full fine-tuning en dos etapas | 2.538.260 | 0,0001 | 17 | 0,7 | 0,978 | 0,817 |
| Full fine-tuning en dos etapas, Batch Normalization fija | 2.538.260 | 0,0001 | 16 | 0,7 | 0,957 | 0,820 |

- Qué capas congelar: en feature extraction probamos congelar todo salvo el módulo final Detect y congelar solo el backbone (capas 0 a 10), entrenando el cuello y Detect. Congelar solo el backbone subió el mAP50-95 de 0,422 a 0,636: el backbone conserva las características generales aprendidas en COCO y el cuello aprende a combinarlas para reconocer cada envase.
- Tasa de aprendizaje: en la búsqueda en grilla 0,001 y 0,003 empataron (0,636 y 0,637); el código elige la de mayor valor, 0,003, aunque con 11 imágenes de validación esa diferencia no es significativa. Con 0,0003 aprende demasiado lento y con 0,01 los pasos son demasiado grandes y el entrenamiento se corta en la época 18.
- Scheduler y augmentation: cosine annealing subió el resultado de 0,637 a 0,688, pero no lo combinamos con las pruebas siguientes, que usan el scheduler lineal; queda como la primera mejora a probar. Las rotaciones bajaron el resultado a 0,603, porque las cajas rotadas quedan más grandes que el producto y en nuestras fotos los productos ya aparecen girados.
- Cuántas capas del backbone congelar: congelar menos capas mejoró en todos los casos respecto del backbone completo (0,637). La mejor opción fue congelar las primeras 8 capas (0,741), que deja entrenar los últimos tres bloques del backbone para adaptarse a los logos y envases. Con 5, 6 y 10 capas el resultado quedó entre 0,678 y 0,701.
- Entrenamiento más largo: con 8 capas congeladas el mejor valor aparecía en la última época de 50, así que el modelo todavía estaba aprendiendo. Con hasta 100 épocas el mAP50-95 subió de 0,741 a 0,820 (mejor época 56, early stopping en la 86) y la precisión de validación de 0,59 a 0,81. Además, con más épocas la tasa de aprendizaje baja más despacio, porque Ultralytics la reduce de forma lineal a lo largo de todo el entrenamiento.
- Full fine-tuning desde COCO: con una tasa de aprendizaje de 0,0001 sube de forma sostenida hasta la época 73, pero llega solo a 0,657 y queda lejos de feature extraction.
- Full fine-tuning en dos etapas: partimos del mejor feature extraction (0,820) y descongelamos toda la red. Si Batch Normalization actualiza sus estadísticas con nuestros lotes de 8 imágenes, el resultado cae hasta 0,586 en la época 5 y no se recupera. Con las estadísticas fijas la caída es mucho menor, hasta cerca de 0,70, y el modelo vuelve a 0,81, pero no supera el punto de partida. Esto indica que gran parte de la caída venía de Batch Normalization.

Elegimos el feature extraction con las primeras 8 capas congeladas y entrenamiento largo: la segunda etapa con Batch Normalization fija empata con él (su mejor punto es la primera época, casi igual a los pesos de partida) y es más compleja. Como comparamos quince entrenamientos con las mismas 11 imágenes de validación, su resultado en validación probablemente sobrestima el rendimiento real.

## Resultados en test

| Modelo | mAP50 | mAP50-95 | Precisión | Recall | F1 | Carritos con la cantidad correcta | Carritos bien clasificados | Unidades sin cobrar | Unidades cobradas de más |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Primeras 8 capas congeladas, hasta 100 épocas | 0,930 | 0,809 | 0,80 | 0,90 | 0,85 | 7 de 11 | 5 de 11 | 4 | 9 |

Precisión, recall y las métricas de carrito usan confianza 0,25 e IoU 0,5. Medimos los carritos de dos formas. Un carrito tiene la cantidad correcta cuando el modelo detecta tantos productos como hay, sin importar la clase. Está bien clasificado cuando además cada producto se detecta con su clase correcta y no hay detecciones de más; es el criterio que importa para cobrar, porque un carrito con la cantidad correcta pero un producto confundido se cobraría mal.

El modelo detecta 36 de los 40 productos de test con su clase correcta. Siete carritos tienen la cantidad correcta, pero dos de ellos están mal clasificados (foto_43 y foto_55), así que solo 5 de los 11 se cobrarían bien. La pomarola Knorr es el producto con menor recall (0,56) y la pomarola Arcor el de menor precisión (0,69). La clase lata no tiene ejemplos en test. Los errores son:

- Variantes parecidas: en foto_43 la pomarola Knorr se predice como Arcor (0,86) y en foto_55 La Tranquera como Taragüí (0,92).
- Detecciones duplicadas: en foto_49 una segunda caja de arvejas (0,75), en foto_94 una caja de Arcor sobre la Knorr y una de garbanzos de baja confianza, y en foto_88 tres cajas de pomarola de más. Los carritos de 8 y 9 productos son los que más cajas de más reciben.
- Oclusiones: en foto_84 la caja de La Tranquera, tapada en parte, no se detecta.
- Lata vista desde arriba: en foto_88 la lata de arvejas se ve desde arriba y apenas asoma el borde de su etiqueta. La anotamos como arvejas, pero el modelo la predice como lata (0,95). Cuenta como error en las métricas, pero en una caja real generaría el aviso para dar vuelta la lata en lugar de cobrar un producto equivocado.

## Tracking

El video video_cinta.mp4 dura 12 segundos (354 cuadros de 464x832 a 30 cuadros por segundo) y muestra nueve productos que se desplazan de izquierda a derecha, superponiéndose entre sí. Acoplamos el modelo elegido al tracker BoT-SORT de Ultralytics y contamos cada ID una sola vez cuando el centro de su caja cruza una línea vertical en el centro del cuadro. La clase de cada ID es la más votada en todos sus cuadros. El video anotado está en video_tracking.mp4: muestra las cajas del modelo final con su ID y su clase, la línea de conteo y la cantidad de productos contados. El notebook lo genera en runs/tracking.mp4 al ejecutarse.

Para no cobrar cajas que aparecen solo por un instante, exigimos que un ID se haya visto en al menos 10 cuadros, un tercio de segundo, antes de contarlo.

| Productos en el video | Cobrados | Cobrados correctamente | IDs asignados |
|---:|---:|---:|---:|
| 9 | 12 | 8 | 33 |

- Correctos: Taragüí, La Tranquera, Nobleza Gaucha, arvejas, queso 4 quesos, queso mozzarella y parmesano y las dos pomarolas. Cada producto tiene un ID largo, de 93 a 154 cuadros, que lo sigue durante toda su pasada aunque se superponga con otros. El voto por mayoría corrigió dos casos: La Tranquera cruzó la línea en un cuadro en que se predecía como pomarola Knorr, y la Knorr vista de espaldas aparece en algunos cuadros como Taragüí, pero las dos tienen la clase correcta en la mayoría de sus cuadros.
- Clase equivocada: la lata de garbanzos se cobró como arvejas (61 de 128 cuadros). Las dos latas son de la misma marca y tienen el mismo diseño, y en el video la de garbanzos pasa girada y con poca luz.
- Cobros de más: tres cajas duplicadas sobre productos que ya tenían su ID, una donde se superponen Taragüí y La Tranquera, una sobre la lata de arvejas y otra sobre la pomarola Knorr. Cruzan la línea con 27, 15 y 24 cuadros, así que el mínimo de 10 cuadros no alcanza para descartarlas.

Ningún producto se cobró dos veces por cambiar de ID: los cobros de más vienen de cajas duplicadas del detector. En el video ninguna lata se ve desde arriba, así que no aparece la clase lata. Además, el video está más oscuro que las fotos del dataset y los productos quedan cortados por los bordes del cuadro.

## Conclusiones

Transfer learning permite pasar de clases genéricas a reconocer la marca y la variante de cada producto con un dataset propio de 94 fotos. Para las latas vistas desde arriba, que la imagen no permite identificar, usamos una clase genérica lata en lugar de asignarles un producto; en una implementación real esa clase debería generar un aviso para dar vuelta la lata. Las decisiones que más mejoraron el modelo fueron qué capas congelar y cuánto entrenar: congelar solo el backbone mejoró mucho respecto de entrenar solo Detect, congelar solo sus primeras 8 capas mejoró todavía más, y entrenar esa configuración hasta 100 épocas llevó el mAP50-95 de validación de 0,741 a 0,820. Las tasas de 0,001 y 0,003 empataron, cosine annealing mejoró con el backbone congelado, y las rotaciones y el full fine-tuning desde COCO no mejoraron. En la segunda etapa, fijar las estadísticas de Batch Normalization redujo mucho la caída al descongelar toda la red, pero no superó a feature extraction.

El modelo final alcanza un mAP50 de 0,930 y un mAP50-95 de 0,809 en test, con precisión de 0,80 y recall de 0,90. Siete de los 11 carritos tienen la cantidad correcta, pero solo 5 quedan además bien clasificados. En el video cobró 12 productos de 9, 8 de ellos correctos. Los errores que quedan son confusiones entre variantes parecidas y cajas duplicadas en las escenas con muchos productos. Como test tiene solo 11 imágenes y 40 objetos, cada error cambia mucho las métricas. Lo primero que mejoraríamos es el dataset, con más fotos de las variantes que se confunden, más escenas con productos superpuestos y fotos con la iluminación de la cinta; en el entrenamiento probaríamos combinar cosine annealing con la configuración final.
