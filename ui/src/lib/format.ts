// How the UI says every value: numbers, dates and the Spanish names of the API's codes.
import type { Speaker, StageId, Status } from "../api/types";

const number = (digits: number) => new Intl.NumberFormat("es", { maximumFractionDigits: digits, minimumFractionDigits: digits });
const ONE = number(1);
const ZERO = number(0);

/** 75.2 -> "1:15"; 3725 -> "1:02:05". */
export function clock(seconds: number): string {
  const s = Math.floor(seconds);
  const pad = (n: number) => String(n).padStart(2, "0");
  const [hh, mm, ss] = [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60];
  return hh ? `${hh}:${pad(mm)}:${pad(ss)}` : `${mm}:${pad(ss)}`;
}

/** Length of something: "< 0,1 s", "0,3 s", "44 s", "2 min 08 s". */
export function duration(seconds: number): string {
  if (seconds > 0 && seconds < 0.05) return "< 0,1 s";
  if (seconds < 9.95) return `${ONE.format(seconds)} s`;
  const s = Math.round(seconds);
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
}

export function size(bytes: number): string {
  const [unit, scale] = bytes < 1e6 ? (["kB", 1e3] as const) : bytes < 1e9 ? (["MB", 1e6] as const) : (["GB", 1e9] as const);
  const value = bytes / scale;
  return `${value < 10 && !Number.isInteger(value) ? ONE.format(value) : ZERO.format(value)} ${unit}`;
}

export const decimal = (x: number) => ONE.format(x);
export const integer = (x: number) => ZERO.format(x);
export const percent = (x: number) => (x > 0 && x < 0.005 ? "< 1 %" : `${ZERO.format(100 * x)} %`);
/** "Ana, Luis y Eva". */
export const listed = (names: string[]) => new Intl.ListFormat("es").format(names);
export const plural = (n: number, one: string, many: string) => `${ZERO.format(n)} ${n === 1 ? one : many}`;
export const date = (iso: string) =>
  new Intl.DateTimeFormat("es", { day: "numeric", month: "short", year: "numeric" }).format(new Date(iso));

const LANGUAGES = new Intl.DisplayNames("es", { type: "language" });
export function language(code: string): string {
  if (code === "und") return "Idioma sin determinar";
  const name = LANGUAGES.of(code) ?? code;
  return name.charAt(0).toUpperCase() + name.slice(1);
}

export const STATUS: Record<Status, string> = { queued: "En cola", running: "Analizando", done: "Listo", failed: "Error" };

export const STAGES: Record<StageId, { name: string; detail: string }> = {
  preprocess: { name: "Preparar el audio", detail: "Convierte el archivo al formato del análisis" },
  segment: { name: "Detectar las voces", detail: "Busca quién habla en cada fragmento" },
  identify: { name: "Separar a los hablantes", detail: "Une las voces de toda la grabación" },
  transcribe: { name: "Transcribir", detail: "Convierte la voz en texto y sitúa cada palabra" },
  assign: { name: "Asignar las palabras", detail: "Decide quién dijo cada una" },
  profile: { name: "Estimar el perfil de voz", detail: "Voz, edad y acento aproximados" },
};

export const FILES: Record<string, string> = {
  "transcript.txt": "Transcripción (TXT)",
  "words.json": "Palabras con tiempos (JSON)",
  "turns.rttm": "Turnos de habla (RTTM)",
  "style.json": "Dinámica por hablante (JSON)",
  "attributes.json": "Perfil de voz (JSON)",
};

export const ATTRIBUTES: Record<string, string> = { sex: "Voz", age_group: "Edad", accent: "Acento" };
const VALUES: Record<string, Record<string, string>> = {
  sex: { female: "Femenina", male: "Masculina" },
  age_group: {
    teens: "10–19", twenties: "20–29", thirties: "30–39", fourties: "40–49",
    fifties: "50–59", sixties: "60–69", seventies: "70 o más",
  },
};
export const attributeValue = (attribute: string, value: string) => VALUES[attribute]?.[value] ?? value;

const index = (label: string) => Number(label.split("_")[1]);

/** Name shown for a speaker: typed by the user, else the matched voice, else "Hablante N". */
export const speakerName = (s: Speaker) => s.name ?? s.identity?.subject ?? defaultName(s.label);
export const defaultName = (label: string) => `Hablante ${index(label) + 1}`;

/** Colour follows the label, never the rank. From the ninth speaker on, grey. */
export const speakerColor = (label: string | null) =>
  label !== null && index(label) < 8 ? `var(--speaker-${index(label) + 1})` : "var(--speaker-other)";
