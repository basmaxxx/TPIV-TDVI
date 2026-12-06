# TP4 - Caja autónoma de supermercado

Integrantes: Alonso, Maia; Arrieta Franco; Basmagi, Agustin

Dataset anotado: https://app.roboflow.com/agustins-workspace-m1naf/tp4-caja-autonoma-productos/5

El código y los resultados están en tp4.ipynb, el dataset en formato YOLO en la carpeta dataset, el video de la cinta en video_cinta.mp4 y el video con el tracking en video_tracking.mp4. El notebook lo corrimos en Google Colab con una GPU T4 y Ultralytics 8.4.227.

## Dataset

Elegimos nueve productos: mate cocido Taragüí, Nobleza Gaucha y La Tranquera, arvejas y garbanzos La Campagnola, queso rallado Finlandia Chef 4 quesos y mozzarella y parmesano, y pomarola Knorr y Arcor. Los elegimos parecidos a propósito (tres mate cocidos, dos latas de la misma marca, dos quesos iguales salvo la variante y dos pomarolas) para ver si el modelo distingue marca y variante.

Sacamos 94 fotos sobre una tela negra que hace de cinta: 40 de un producto solo en distintas posiciones y 54 escenas de dos a nueve productos, varias con productos superpuestos o tapados en parte. Anotamos 225 cajas a mano, las ajustamos con SAM 2 y revisamos todo foto por foto. Cuando una lata se ve desde arriba solo se ve la tapa, que es igual en las arvejas y en los garbanzos, así que en esos casos no adivinamos: usamos una clase genérica, lata (15 cajas). En una caja real esa clase no se cobraría, sino que avisaría para que den vuelta la lata y recién ahí se identifique.

Muchas escenas son la misma combinación de productos reacomodada varias veces. Al principio las habíamos repartido entre los tres conjuntos, pero así test tenía fotos casi iguales a las de entrenamiento, así que dejamos cada serie entera en un solo conjunto. Las escenas grandes, de ocho o nueve productos, siempre tienen los mismos productos, así que esas sí quedan repartidas.

Todas las fotos tienen la misma luz y el enunciado pide iluminación variable. Como no podíamos volver a sacar fotos, a cada foto de entrenamiento le hicimos una versión con otra iluminación aplicando un filtro de color: más oscura, más clara, más cálida o más fría. Con estas versiones el dataset queda en 162 fotos y 363 cajas.

| Conjunto | Fotos | Cajas |
|---|---:|---:|
| Entrenamiento | 136 | 276 |
| Validación | 13 | 39 |
| Test | 13 | 48 |
| Total | 162 | 363 |

Algunas clases quedan con muy pocos ejemplos en validación y test (por ejemplo, una sola caja de queso mozzarella en validación y dos de Taragüí en test), así que cada error mueve bastante las métricas.

## Línea de base

YOLO26n preentrenado en COCO, sin entrenar, encontró 41 de los 225 productos con IoU de al menos 0,5 (4 de 48 en test), siempre con clases genéricas: 33 de esas 41 son book. Cada predicción cuenta para un solo producto. Las latas casi no las detecta y el queso 4 quesos nunca. No distingue marcas ni variantes, así que no sirve para cobrar.

## Entrenamiento

Usamos YOLO26n con imágenes de 640 píxeles, lotes de 8 y hasta 50 épocas, con early stopping a las 15 épocas sin mejora. Ultralytics por defecto acumula gradientes hasta juntar 64 imágenes antes de actualizar los pesos, lo que con tan pocas fotos daba una o dos actualizaciones por época, así que pusimos nbs igual al lote.

Para comparar los modelos usamos el mAP, que es la métrica estándar en detección de objetos. Una predicción cuenta como acierto si tiene la clase correcta y su caja se superpone con la real con un IoU mínimo. Con eso, para cada clase se calcula el AP, el área bajo la curva de precisión y recall, que no depende de elegir un umbral de confianza, y el mAP es el promedio de todas las clases. El mAP50 pide un IoU de al menos 0,5, es decir, que la caja esté más o menos bien ubicada. El mAP50-95 promedia los umbrales de 0,5 a 0,95, así que además premia que la caja quede bien ajustada al producto. Todas las elecciones las hicimos con el mAP50-95 de validación, porque es más exigente y separa mejor modelos que con el mAP50 dan parecido. Como para la caja también importa no confundir productos ni cobrar de más, en test agregamos métricas de negocio.

| Entrenamiento | Parámetros entrenables | Learning rate | Épocas | Minutos | mAP50 val | mAP50-95 val |
|---|---:|---:|---:|---:|---:|---:|
| Feature extraction, solo Detect | 275.636 | 0,001 | 43 | 3,1 | 0,691 | 0,564 |
| Feature extraction, backbone congelado | 1.172.788 | 0,0003 | 43 | 3,3 | 0,861 | 0,798 |
| Feature extraction, backbone congelado | 1.172.788 | 0,001 | 50 | 3,8 | 0,900 | 0,779 |
| Feature extraction, backbone congelado | 1.172.788 | 0,003 | 50 | 3,9 | 0,881 | 0,769 |
| Feature extraction, backbone congelado | 1.172.788 | 0,01 | 50 | 3,9 | 0,907 | 0,767 |
| Backbone congelado + cosine annealing | 1.172.788 | 0,0003 | 50 | 3,8 | 0,893 | 0,837 |
| Backbone congelado + rotaciones | 1.172.788 | 0,0003 | 50 | 3,8 | 0,825 | 0,680 |
| Primeras 5 capas congeladas | 2.463.412 | 0,0003 | 44 | 3,5 | 0,878 | 0,803 |
| Primeras 6 capas congeladas | 2.315.700 | 0,0003 | 42 | 3,4 | 0,876 | 0,814 |
| Primeras 8 capas congeladas | 1.933.236 | 0,0003 | 50 | 3,9 | 0,898 | 0,839 |
| Primeras 10 capas congeladas | 1.422.516 | 0,0003 | 37 | 2,9 | 0,883 | 0,842 |
| Primeras 10 capas congeladas, hasta 100 épocas | 1.422.516 | 0,0003 | 84 | 6,6 | 0,886 | 0,836 |
| Full fine-tuning desde COCO | 2.538.260 | 0,0001 | 100 | 8,4 | 0,854 | 0,816 |
| Full fine-tuning en dos etapas | 2.538.260 | 0,0001 | 16 | 1,3 | 0,843 | 0,799 |
| Full fine-tuning en dos etapas, Batch Normalization fija | 2.538.260 | 0,0001 | 50 | 4,1 | 0,897 | 0,864 |

Las pruebas que congelan 5, 6, 8 y 10 capas usan cosine annealing.

- Qué capas congelar: entrenar el cuello además de Detect subió de 0,564 a 0,779 con la misma tasa.
- Tasa de aprendizaje: ganó 0,0003, pero las cuatro quedaron entre 0,767 y 0,798, y con 13 fotos de validación esa diferencia no es muy confiable.
- Scheduler y augmentation: cosine annealing subió de 0,798 a 0,837 y lo dejamos para lo que sigue. Las rotaciones bajaron a 0,680, porque la caja rotada queda más grande que el producto y los productos ya aparecen girados en las fotos.
- Fine-tuning parcial: congelar 8 o 10 capas dio casi lo mismo que el backbone entero con cosine annealing (0,839 y 0,842 contra 0,837), y congelar 5 o 6 un poco menos. Entrenar con hasta 100 épocas no mejoró, porque con 50 el early stopping ya cortaba en la época 37.
- Full fine-tuning: desde COCO llegó a 0,816 y todavía subía despacio al final. En dos etapas, partiendo de las 10 capas congeladas, si Batch Normalization actualiza sus estadísticas el modelo cae enseguida (0,670 en la época 7) y no se recupera. Con las estadísticas fijas también baja al principio, pero después sube hasta 0,864.

Elegimos el fine-tuning en dos etapas con Batch Normalization fija. Como lo elegimos entre quince entrenamientos con las mismas fotos de validación, su valor de validación probablemente es algo optimista.

## Resultados en test

| Modelo | mAP50 | mAP50-95 | Precisión | Recall | F1 | Carritos con la cantidad correcta | Carritos bien clasificados | Unidades sin cobrar | Unidades cobradas de más | Avisos de lata |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full fine-tuning en dos etapas, Batch Normalization fija | 0,959 | 0,891 | 0,85 | 0,83 | 0,84 | 10 de 13 | 4 de 13 | 8 | 6 | 2 |

Precisión, recall y las métricas de carrito usan confianza 0,25 e IoU 0,5. Cada foto de test es un carrito. Tiene la cantidad correcta cuando el modelo detecta tantos productos como hay, sin importar la clase, y está bien clasificado cuando detecta cada producto con su clase y nada de más, que es lo que hace falta para cobrar bien. Una predicción de lata no se cobra: cuenta como aviso.

Test da algo más alto que validación (0,891 contra 0,864 de mAP50-95). Con 13 fotos en cada conjunto eso depende mucho de qué escenas tocaron en cada uno, así que no lo tomamos como que el modelo ande mejor con fotos nuevas.

El error más común es con la pomarola Knorr (recall 0,60): en foto_42, foto_82 y foto_94 sale como Arcor, en foto_41 como Taragüí y en foto_43 aparece una caja de Arcor de más sobre ella. Por eso Arcor tiene la peor precisión (0,64). Además, en foto_73 el queso mozzarella sale como 4 quesos, en foto_83 y foto_84 no detecta dos cajas de mate cocido tapadas por otros productos, y en foto_88 la lata de arvejas vista desde arriba sale como lata. Eso último cuenta como error, pero en la caja daría un aviso en vez de un cobro equivocado.

## Tracking

El video video_cinta.mp4 dura 12 segundos (354 cuadros de 464x832 a 30 cuadros por segundo) y muestra nueve productos que pasan de izquierda a derecha, varios superpuestos. Usamos el modelo elegido con el tracker BoT-SORT de Ultralytics. Un ID se cobra una vez, cuando su centro cruza una línea vertical en el medio del cuadro y ya lleva al menos 10 cuadros visto. La clase es la más votada hasta ese momento. El video anotado está en video_tracking.mp4.

| Productos en el video | Cobrados | Cobrados correctamente | IDs asignados |
|---:|---:|---:|---:|
| 9 | 12 | 6 | 35 |

- Bien: Taragüí, Nobleza Gaucha, los dos quesos y las dos pomarolas, cada uno con un ID largo (de 122 a 164 cuadros) durante toda la pasada.
- Clase equivocada: La Tranquera se cobró como pomarola Knorr; la lata de arvejas, como queso mozzarella, porque entra cortada por el borde al lado de los quesos; y la lata de garbanzos, como arvejas. En esta última, contando todos sus cuadros gana garbanzos, pero al momento de cruzar la línea ganaba arvejas.
- De más: dos cajas duplicadas, una sobre el 4 quesos y otra sobre la pomarola Arcor, y la lata de garbanzos, que perdió su ID por un rato y se cobró dos veces.

Las latas son lo que peor anda en el video: pasan giradas, cortadas y con poca luz, y casi no tenemos fotos de latas así. El mínimo de 10 cuadros lo elegimos mirando este mismo video, así que el conteo es algo optimista.

## Conclusiones

Con transfer learning y un dataset propio de 162 fotos el modelo pasa de clases genéricas a reconocer la marca y la variante de cada producto. Lo que más mejoró fue entrenar el cuello además de Detect y usar cosine annealing. Cuántas capas congelar cambió poco, y el mejor resultado fue el fine-tuning en dos etapas con Batch Normalization fija; sin fijarla, el modelo empeora apenas se descongela la red.

En test el modelo da un mAP50 de 0,959 y un mAP50-95 de 0,891, pero solo 4 de los 13 carritos se cobrarían exactamente bien, sobre todo por la confusión entre las dos pomarolas. En el video cobró 12 productos de 9, 6 bien. Con validación y test de 13 fotos cada uno, estos números pueden cambiar bastante con otras fotos. Lo primero que haríamos es sacar más fotos: de las pomarolas, de latas en distintas posiciones, con otras luces y con productos arrugados o aplastados.
