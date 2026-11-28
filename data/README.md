Colocar aquí el dataset propio exportado en formato YOLO y el video de los productos.

Estructura convencional: `productos/images/train`, `productos/images/val`, `productos/images/test` y sus correspondientes `productos/labels/train`, `productos/labels/val`, `productos/labels/test`.

Cada imagen necesita su `.txt` con el mismo nombre base. Para una imagen sin objetos crear un archivo vacío; así el validador distingue negativos de anotaciones faltantes. La exportación `train/images` y `train/labels` también se admite configurando las rutas en `configs/dataset.json`.

Estos archivos no se incorporan a Git por defecto. Agregar el enlace al dataset anotado en `INFORME.md`.
