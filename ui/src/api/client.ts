// Client of docs/api/openapi.yaml, and the only source of data of the UI.
import type { Recording, Result, Speaker, System, Upload } from "./types";

const BASE = ((import.meta.env.VITE_API_URL as string | undefined) ?? "/api/v1").replace(/\/$/, "");
const recordingUrl = (id: string, rest = "") => `${BASE}/recordings/${encodeURIComponent(id)}${rest}`;

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("No hay conexión con el servidor. Comprueba que está en marcha y vuelve a intentarlo.");
  }
  if (response.status === 204) return undefined as T;
  const body: unknown = await response.json().catch(() => null);
  if (response.ok && body !== null) return body as T;
  const detail = (body as { detail?: unknown } | null)?.detail;
  throw new Error(
    typeof detail === "string" ? detail : `El servidor no está disponible o ha fallado (${response.status}). Comprueba que está en marcha.`,
  );
}

export const api = {
  getSystem: () => request<System>(`${BASE}/system`),
  listRecordings: () => request<Recording[]>(`${BASE}/recordings`),
  getRecording: (id: string) => request<Recording>(recordingUrl(id)),
  getResult: (id: string) => request<Result>(recordingUrl(id, "/result")),
  deleteRecording: (id: string) => request<void>(recordingUrl(id), { method: "DELETE" }),
  createRecording({ file, language, num_speakers, noise_reduction }: Upload) {
    const body = new FormData();
    body.append("file", file);
    if (language) body.append("language", language);
    if (num_speakers) body.append("num_speakers", String(num_speakers));
    body.append("noise_reduction", String(noise_reduction));
    return request<Recording>(`${BASE}/recordings`, { method: "POST", body });
  },
  renameSpeaker: (id: string, label: string, name: string | null) =>
    request<Speaker>(recordingUrl(id, `/speakers/${label}`), {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  audioUrl: (id: string) => recordingUrl(id, "/audio"),
  fileUrl: (id: string, name: string) => recordingUrl(id, `/files/${encodeURIComponent(name)}`),
};
