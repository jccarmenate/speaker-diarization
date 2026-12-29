import { useRef, useState, type DragEvent, type FormEvent } from "react";
import { Link, useNavigate } from "react-router";
import { useCreateRecording, useRecordings, useSystem } from "../api/queries";
import type { System } from "../api/types";
import { ErrorPage } from "../components/ErrorPage";
import { Icon } from "../components/Icon";
import { RecordingsTable } from "../components/RecordingsTable";
import { language, size } from "../lib/format";

const RECENT = 5;
const MAX_SPEAKERS = 10;

export function HomePage() {
  const system = useSystem();
  const recordings = useRecordings();
  const error = system.error ?? recordings.error;
  if (error) return <ErrorPage error={error} />;
  if (!system.data || !recordings.data) return null;
  return (
    <div className="page">
      <title>Nuevo análisis · Diarize</title>
      <h1>Nuevo análisis</h1>
      <p className="lede">Sube una grabación para saber quién habló, cuándo y qué dijo.</p>
      <UploadForm system={system.data} />
      <div className="section-head">
        <h2>Recientes</h2>
        {recordings.data.length > RECENT && <Link to="/grabaciones">Ver todas</Link>}
      </div>
      <RecordingsTable recordings={recordings.data.slice(0, RECENT)} empty="Aquí aparecerán tus grabaciones." />
    </div>
  );
}

function UploadForm({ system }: { system: System }) {
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [problem, setProblem] = useState("");
  const [over, setOver] = useState(false);
  const create = useCreateRecording();
  const navigate = useNavigate();
  const formats = system.extensions.map((e) => e.slice(1).toUpperCase()).join(", ");

  function choose(chosen: File | undefined) {
    if (!chosen) return;
    create.reset();
    const extension = chosen.name.slice(chosen.name.lastIndexOf(".")).toLowerCase();
    if (!system.extensions.includes(extension)) {
      setProblem(`«${chosen.name}» no es un formato admitido. Usa ${formats}.`);
    } else if (chosen.size > system.max_upload_bytes) {
      setProblem(`El archivo pesa ${size(chosen.size)} y el máximo es ${size(system.max_upload_bytes)}.`);
    } else {
      setProblem("");
      setFile(chosen);
    }
  }

  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!file) {
      setProblem("Elige primero un archivo de audio o vídeo.");
      input.current?.focus();
      return;
    }
    const data = new FormData(e.currentTarget);
    create.mutate(
      {
        file,
        language: String(data.get("language")) || null,
        num_speakers: Number(data.get("num_speakers")) || null,
        noise_reduction: data.has("noise_reduction"),
      },
      { onSuccess: (recording) => navigate(`/g/${encodeURIComponent(recording.id)}`) },
    );
  }

  const drag = (inside: boolean) => (e: DragEvent) => { e.preventDefault(); setOver(inside); };
  const message = problem || create.error?.message;
  return (
    <form className="card upload" noValidate onSubmit={submit}>
      <div>
        <input
          ref={input} id="file" type="file" className="sr" accept={system.extensions.join(",")}
          onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }}
        />
        <div
          className={`drop${over ? " over" : ""}${file ? " has-file" : ""}`}
          onDragOver={drag(true)} onDragLeave={drag(false)}
          onDrop={(e) => { drag(false)(e); choose(e.dataTransfer.files[0]); }}
        >
          {file ? (
            <>
              <span className="file-icon"><Icon name="file" /></span>
              <div className="file-name"><strong>{file.name}</strong><span>{size(file.size)}</span></div>
              <button type="button" className="icon-btn" aria-label="Quitar archivo" onClick={() => { setFile(null); input.current?.focus(); }}>
                <Icon name="close" />
              </button>
            </>
          ) : (
            <>
              <Icon name="upload" />
              <strong>Arrastra aquí un audio o un vídeo</strong>
              <label className="btn" htmlFor="file">Elegir archivo</label>
              <span className="hint">{formats}. Hasta {size(system.max_upload_bytes)}.</span>
            </>
          )}
        </div>
        {message && <p className="error" role="alert">{message}</p>}
      </div>
      <div className="options">
        <label className="field">
          Idioma
          <select name="language">
            <option value="">Detectar automáticamente</option>
            {system.languages.map((code) => <option key={code} value={code}>{language(code)}</option>)}
          </select>
        </label>
        <label className="field">
          Número de hablantes
          <select name="num_speakers">
            <option value="">Estimar automáticamente</option>
            {Array.from({ length: MAX_SPEAKERS }, (_, i) => <option key={i} value={i + 1}>{i + 1}</option>)}
          </select>
          <span className="hint">Si sabes cuántas personas hablan, indícalo.</span>
        </label>
        <label className="check">
          <input type="checkbox" name="noise_reduction" />
          <span>Reducir el ruido<span className="hint">Para grabaciones con ruido de fondo constante.</span></span>
        </label>
        <button className="btn btn-primary" disabled={create.isPending}>{create.isPending ? "Subiendo…" : "Analizar"}</button>
      </div>
    </form>
  );
}
