# Guía de anotación de las grabaciones en español

Cómo grabar y anotar cada grabación propia para que el sistema pueda evaluarse con ella: quién habla y cuándo (RTTM), qué dice (palabras con tiempo) y quién es cada hablante (metadatos). Todos los miembros anotan algunas grabaciones durante las primeras semanas.

## 1. Antes de grabar

- Cada participante firma el [consentimiento informado](consent_form.md) **antes** de grabar. Sin consentimiento firmado, no hay grabación.
- Cada participante recibe un código, `P001`, `P002`…, y es el mismo en todas las grabaciones en que aparezca. Los nombres reales solo figuran en el consentimiento en papel; nunca en archivos, etiquetas ni transcripciones.
- Grabaciones de **3 a 10 minutos**, con **2 a 5 hablantes** y conversación natural: reunión, debate o entrevista. Conviene que haya algo de habla solapada, porque es uno de los factores que estudiamos.
- Usa un solo micrófono o el móvil en el centro de la mesa, a 16 kHz o más. Anota la sala y el dispositivo en `speakers.json` (sección 6).
- **Audio de enrolamiento** (solo si el participante lo autoriza): unos 30 s de habla del participante solo, guardados en `data/raw/es_recordings/enrollment/<código>.wav`. Sirve para la identificación de hablantes (P5).

## 2. Entregables por grabación

Una carpeta `data/raw/es_recordings/<uri>/`, donde `<uri>` es una palabra sin espacios, por ejemplo `es_reunion01`:

| Archivo | Quién lo hace | Contenido |
|---|---|---|
| `audio.wav` | quien graba | el audio. El preprocesamiento de P3 lo pasa a 16 kHz mono |
| `labels.txt` | quien anota | etiquetas de Audacity, una por turno (sección 4) |
| `speakers.json` | quien anota | metadatos de cada hablante (sección 6) |
| `turns.rttm`, `words.json` | `scripts/labels_to_contract.py` | se generan a partir de `labels.txt` |

Nada de esto se sube al repositorio (`data/raw/` está en `.gitignore`). Se comparte por la carpeta privada del equipo.

## 3. Qué es un turno

- Un turno es un tramo de habla continua de **un** hablante. Si ese hablante calla **más de 0,5 s**, empieza otro turno.
- **Solapamientos**: si dos personas hablan a la vez, cada una tiene su propio turno completo y los turnos se superponen. No se recorta ninguno.
- **Respuestas breves** («sí», «ajá», «vale»): son turnos propios, aunque se solapen con otro hablante.
- **Ruidos** (risas, toses, golpes, silencio): no son habla y no se anotan. Una risa dentro de una frase queda dentro del turno.
- **Límites**: ajústalos con la forma de onda o el espectrograma, con una precisión de unos ±0,1 s. Empieza el turno en el primer sonido de la palabra y termínalo en el último.

## 4. Anotar en Audacity

1. Abre el audio y crea una pista de etiquetas: *Pistas → Añadir nueva → Pista de etiquetas*.
2. Selecciona el tramo de un turno, pulsa **Ctrl+B** y escribe la etiqueta: `S1: texto del turno`.
   - `S1`, `S2`… identifican a los hablantes de **esta** grabación, en orden de aparición. El `:` separa el hablante del texto.
   - Los turnos solapados se anotan igual: las etiquetas pueden superponerse.
3. Exporta con *Archivo → Exportar → Exportar etiquetas…* como `labels.txt`, en la carpeta de la grabación.
4. Convierte el archivo y comprueba que carga:

   ```
   python scripts/labels_to_contract.py data/raw/es_recordings/<uri>/labels.txt
   ```

   El script escribe `turns.rttm` y `words.json` y muestra cuántos turnos, palabras y hablantes encontró. Si una línea está mal formada, indica el número de línea.

Los tiempos de cada palabra se reparten dentro del turno según su longitud. Es una primera estimación: cpWER no necesita más, y tcpWER tolera 5 s. Cuando P3 tenga el alineamiento forzado, se podrán refinar.

## 5. Cómo transcribir

- **Literal**: se escribe lo que se dice, incluidas repeticiones y frases sin terminar.
- Ortografía estándar con tildes y **números en letras** («veintitrés», no «23»).
- **Puntuación final obligatoria**: cada frase termina en `.`, `?`, `!` o `…` (esta última si queda sin acabar), pegado a la última palabra: `S1: ¿Vienes mañana? Yo sí.` El sistema usa los finales de frase para detectar cambios de hablante. Si un turno se corta por una pausa a mitad de frase, no pongas nada en el corte. Las comas y el resto de signos son opcionales.
- Una palabra cortada se escribe como suena, con guion al final: `pro-`.
- Si un tramo no se entiende, no lo inventes. Si no se entiende nada del turno, anota el turno igualmente con el texto `S2:` vacío.
- Muletillas («eh», «este», «o sea»): se transcriben.

## 6. `speakers.json`

Una entrada por etiqueta. `age` en años, tal como la declara el participante. `sex` y `accent`/`native_language` también son los declarados.

```json
[
  {"label": "S1", "subject": "P003", "sex": "female", "age": 24, "native_language": "Spanish", "accent": "Caribe", "consent_id": "C003"},
  {"label": "S2", "subject": "P007", "sex": "male", "age": 31, "native_language": "Spanish", "accent": "Rioplatense", "consent_id": "C007"}
]
```

Si un dato no se autorizó o no se declaró, déjalo en `null`. Para la grabación completa, apunta en la descripción de la carpeta compartida la sala, el dispositivo y si hubo ruido de fondo.

## 7. Control de calidad

- **Doble anotación**: al menos el 10 % de las grabaciones las anotan dos personas por separado. Entre ambas se mide el DER, que debería quedar por debajo del 5 %. Si no, se revisan juntas los criterios de la sección 3.

  ```python
  from src.core.contracts import Turns
  from src.evaluation.metrics import diarization_error
  diarization_error(Turns.load("…/anotador_a"), Turns.load("…/anotador_b"))["der"]
  ```

- Cuando haya varias grabaciones, crea o actualiza los *splits* con `python scripts/make_splits.py es_recordings` y súbelos (`data/splits/es_recordings/`). Una grabación ya asignada no cambia de *split*.
- Antes de compartir, revisa que no quede ningún nombre real en las etiquetas ni en `speakers.json`.
