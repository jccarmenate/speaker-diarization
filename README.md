# Speaker Diarization

Proyecto final de Machine Learning: identificación de hablantes y diarización.

Dado un audio o video, determinar **quién** dijo **qué**, **cuándo** y **dónde** (en qué parte del archivo).

## Contenido

| Carpeta | Qué hay |
|---|---|
| [`docs/fundamentals/`](docs/fundamentals/) | Marco teórico: ASR, diarización en tres fases al estilo de pyannote, fusión palabra-hablante y análisis de atributos vocales. |
| [`docs/state_of_the_art/`](docs/state_of_the_art/) | Estado del arte: el artículo del equipo, su matriz y los bancos de referencias con los PDF, la síntesis y la matriz de criterios. |
| [`docs/presentation/`](docs/presentation/) | Presentación del marco teórico. |
| [`src/`](src/) | Código: un paquete por bloque (`diarization/segmentation`, `diarization/clustering`, `diarization/reconstruction`, `diarization/oracle`, `asr`, `fusion`, `attributes`, `evaluation`) y los contratos compartidos en `core/contracts`. |
| [`configs/`](configs/) | Parámetros del sistema (Tabla 2 del diseño). |
| [`data/`](data/README.md) | Corpus, *splits* versionados y cómo descargarlos; guía de anotación y consentimiento en [`docs/data/`](docs/data/). |
| [`tests/`](tests/) | Tests por módulo. |

## Cómo contribuir

El desarrollo se organiza en [issues](https://github.com/jccarmenate/speaker-diarization/issues) por milestone (M0–M4) sobre la rama `develop`. Ramas, commits, PRs, contratos y mocks: ver [CONTRIBUTING.md](CONTRIBUTING.md).
