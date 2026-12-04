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

| Enfoque | Parámetros entrenables | Learning rate | Épocas | Minutos | mAP50 val | mAP50-95 val |
|---|---:|---:|---:|---:|---:|---:|
| Feature extraction | 274.664 | 0,001 | 35 | 5,2 | 0,561 | 0,492 |
| Full fine-tuning | 2.537.288 | 0,0001 | 35 | 9,7 | 0,359 | 0,306 |

En feature extraction congelamos todas las capas salvo el módulo final `Detect`; en full fine-tuning entrenamos la red completa con una tasa de aprendizaje diez veces menor. Ambos tuvieron su mejor resultado en la época 20 y el early stopping los detuvo en la 35. Feature extraction fue mejor y tardó la mitad. En full fine-tuning la pérdida de clasificación baja mucho más lento. Creemos que influyen la salida nueva del módulo Detect, que aprende lento con esa tasa de aprendizaje, y las estadísticas de Batch Normalization, que se recalculan con lotes chicos de solo 45 imágenes. Elegimos feature extraction.

## Resultados en test

| mAP50 | mAP50-95 | Precisión | Recall | Carritos correctos | Unidades sin cobrar | Unidades cobradas de más |
|---:|---:|---:|---:|---:|---:|---:|
| 0,451 | 0,384 | 0,41 | 0,43 | 0 de 7 | 13 | 14 |

Precisión, recall y las métricas de carrito usan confianza 0,25 e IoU 0,5. Un carrito es correcto cuando el modelo cuenta exactamente las unidades de cada producto.

El modelo reconoce los fideos Don Vicente en 4 de las 5 fotos donde aparecen, la avena en 3 de 5 y la Imperial en 2 de 3, incluso en escenas con seis productos superpuestos. En la mayoría de los errores la caja está bien ubicada pero la clase es incorrecta:

- La Corona, vista del lado de la etiqueta trasera, se predice como Imperial con confianza alta, y el vino visto desde arriba se predice como Corona o Imperial.
- Los fideos Don Vicente se predicen como Matarazzo en una foto.
- El puré De la Huerta, con solo 4 ejemplos de entrenamiento, nunca recibe su clase, y el Marolio apoyado sobre los fideos se predice como avena.

Además, el Matarazzo no se detecta en una foto movida y un teclado en el borde de una foto genera una predicción de vino.

En una primera versión del dataset, con seis productos y sin Matarazzo ni Corona, el mismo procedimiento alcanzó un mAP50 de 0,665 en test. Agregar variantes parecidas hace el problema más difícil.

## Tracking

**Pendiente:** grabar el video de la cinta y ejecutar la sección 4 del notebook, que acopla el modelo a BoT-SORT y cuenta cada ID una vez al cruzar una línea.

## Conclusiones

El transfer learning permite pasar de clases genéricas a reconocer la marca de varios productos con pocas fotos, y con tan pocos datos conviene congelar el extractor. El modelo todavía no alcanza para una caja autónoma: ningún carrito de test se cobró exactamente. El modelo ubica bien los productos pero confunde los que tienen envases parecidos, y el test tiene solo 7 imágenes. Lo primero que mejoraríamos es el dataset, con más fotos de las variantes que se confunden fotografiadas juntas y de ambos lados del envase.
