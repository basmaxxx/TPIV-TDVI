# TP4 - Caja autónoma de supermercado

**Integrantes:** [completar]

**Dataset anotado:** [completar con el link de Roboflow]

El código y los resultados están en `tp4.ipynb`, y el dataset en formato YOLO en la carpeta `dataset`.

## Dataset

Elegimos ocho productos: avena Quaker Tradicional, puré de tomate Marolio, vino Omnium Cabernet Sauvignon, cerveza Imperial Golden, fideos Don Vicente tirabuzón, puré de tomate De la Huerta, fideos Matarazzo tirabuzón y cerveza Corona. Incluimos tres pares de variantes del mismo tipo de producto: dos purés de tomate, dos cervezas en botella de vidrio y dos paquetes de fideos tirabuzón.

Tomamos 58 fotos en dos sesiones, sobre una mesa de madera y sobre un mantel oscuro, simulando la cinta de la caja. Incluimos fotos de cada producto rotado, acostado, desde distintos ángulos y de ambos lados del envase, y escenas con varios productos, oclusiones parciales e iluminación natural variable. Anotamos 125 cajas: las marcamos de forma aproximada, las ajustamos al borde del producto con SAM 2 y revisamos todas a mano.

Separamos las particiones por escena, para que fotos casi iguales no queden en conjuntos distintos: entrenamiento tiene 45 imágenes y 76 objetos, validación 6 imágenes y 21 objetos y test 7 imágenes y 28 objetos.

## Línea de base

YOLO26n preentrenado en COCO localizó 51 de los 125 productos, siempre con clases genéricas: las cervezas y el vino como `bottle`, las cajas y los purés como `book`. Los paquetes de fideos casi nunca se detectan. El modelo no distingue marcas ni variantes, por lo que no sirve para cobrar.

## Transfer learning

Todas las decisiones las tomamos con el mAP50-95 de validación, sin mirar test.

| Entrenamiento | Parámetros entrenables | Learning rate | Épocas | Minutos | mAP50 val | mAP50-95 val |
|---|---:|---:|---:|---:|---:|---:|
| Feature extraction, solo `Detect` | 274.664 | 0,001 | 35 | 5,5 | 0,561 | 0,492 |
| Feature extraction, backbone congelado | 1.171.816 | 0,0003 | 50 | 8,2 | 0,638 | 0,538 |
| Feature extraction, backbone congelado | 1.171.816 | 0,001 | 49 | 8,1 | 0,766 | 0,696 |
| Feature extraction, backbone congelado | 1.171.816 | 0,003 | 45 | 7,2 | 0,834 | 0,717 |
| Feature extraction, backbone congelado | 1.171.816 | 0,01 | 16 | 2,7 | 0,236 | 0,115 |
| Backbone congelado + cosine annealing | 1.171.816 | 0,003 | 43 | 7,0 | 0,819 | 0,662 |
| Backbone congelado + rotaciones | 1.171.816 | 0,003 | 41 | 6,7 | 0,845 | 0,557 |
| Primeras 5 capas congeladas | 2.462.440 | 0,003 | 50 | 9,1 | 0,855 | 0,664 |
| Primeras 6 capas congeladas | 2.314.728 | 0,003 | 50 | 9,0 | 0,880 | 0,754 |
| Primeras 8 capas congeladas | 1.932.264 | 0,003 | 50 | 8,7 | 0,887 | 0,733 |
| Primeras 10 capas congeladas | 1.421.544 | 0,003 | 36 | 6,1 | 0,825 | 0,543 |
| Full fine-tuning desde COCO | 2.537.288 | 0,0001 | 100 | 22,8 | 0,634 | 0,568 |
| Full fine-tuning en dos etapas | 2.537.288 | 0,0001 | 33 | 7,3 | 0,900 | 0,759 |

- **Qué capas congelar:** en feature extraction probamos congelar todo salvo el módulo final `Detect` y congelar solo el backbone (capas 0 a 10), entrenando el cuello y `Detect`. Congelar solo el backbone fue la mejora más grande: conserva las características generales aprendidas en COCO, como bordes, colores y texturas, y deja que las capas finales aprendan a combinarlas para reconocer cada envase.
- **Tasa de aprendizaje:** una búsqueda en grilla mostró que 0,003 es la mejor. Con 0,0003 aprende demasiado lento y con 0,01 diverge.
- **Scheduler y augmentation:** cosine annealing no mejoró. Las rotaciones subieron el mAP50 pero bajaron el mAP50-95, porque las cajas rotadas quedan más grandes que el producto.
- **Cuántas capas del backbone congelar:** congelar solo las primeras 6 capas fue mejor que congelar el backbone completo (0,754 frente a 0,717): los últimos bloques del backbone también se adaptan a los envases. Congelar 5 o 10 capas dio peor resultado. Que 10 capas den bastante menos que 11 muestra lo ruidosa que es la validación con 6 imágenes.
- **Full fine-tuning desde COCO:** con una tasa de aprendizaje de 0,0001 avanza muy lento. En 100 épocas todavía no converge y queda lejos de feature extraction.
- **Full fine-tuning en dos etapas:** partir de los pesos del mejor feature extraction (6 capas congeladas) y descongelar toda la red dio el mejor resultado en validación, en la época 18. Elegimos este modelo, aunque la diferencia con feature extraction es muy chica y validación tiene solo 6 imágenes.

## Resultados en test

| Modelo | mAP50 | mAP50-95 | Precisión | Recall | Carritos correctos | Unidades sin cobrar | Unidades cobradas de más |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inicial (solo `Detect`) | 0,451 | 0,384 | 0,41 | 0,43 | 0 de 7 | 13 | 14 |
| Final (dos etapas) | 0,913 | 0,773 | 0,82 | 0,82 | 4 de 7 | 2 | 2 |

Precisión, recall y las métricas de carrito usan confianza 0,25 e IoU 0,5. Un carrito es correcto cuando el modelo cuenta exactamente las unidades de cada producto.

El modelo final acierta 23 de los 28 productos de test y cinco de las ocho clases tienen AP50 de 1,00. Detecta la Corona y el Matarazzo sin cajas duplicadas y encuentra la cerveza, el vino, los fideos y el puré De la Huerta en todas las escenas de seis productos. Los errores que quedan son:

- **Marolio en la escena simple:** el Marolio apoyado sobre la bolsa de fideos no se detecta en ninguna de las dos fotos.
- **Purés de tomate:** en dos escenas un puré recibe además una caja con la clase del otro puré, por lo que se cobra un producto de más.
- **Avena tapada:** la caja de avena se corre hacia los fideos y no coincide con la avena real.

Dos de los cuatro carritos correctos lo son por compensación: las cantidades coinciden, pero una de las cajas está sobre otro producto.

## Tracking

**Pendiente:** grabar el video de la cinta y ejecutar la sección 4 del notebook, que acopla el modelo a BoT-SORT y cuenta cada ID una vez al cruzar una línea.

## Conclusiones

Transfer learning permite pasar de clases genéricas a reconocer la marca de cada producto con pocas fotos. La decisión que más mejoró el modelo fue congelar solo el backbone, y congelar solo sus primeras 6 capas mejoró un poco más; la búsqueda de la tasa de aprendizaje también ayudó, y ajustar toda la red en una segunda etapa dio una mejora chica. El modelo final duplica el mAP50 de test del modelo inicial (0,913 frente a 0,451), pero todavía no alcanza para una caja autónoma: 4 de los 7 carritos de test se cobraron exactamente, dos de ellos por compensación de errores, y el test tiene solo 7 imágenes. Lo primero que mejoraríamos es el dataset, con más fotos de las variantes que se confunden fotografiadas juntas y más escenas con oclusiones.
