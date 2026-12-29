import { useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api } from "../api/client";
import { isActive, useRecording, useResult, useSystem } from "../api/queries";
import type { Recording, Result, System } from "../api/types";
import { DeleteRecording } from "../components/DeleteRecording";
import { ErrorPage } from "../components/ErrorPage";
import { Icon } from "../components/Icon";
import { PlayerBar } from "../components/PlayerBar";
import { SpeakerPanel } from "../components/SpeakerPanel";
import { SpeakersTab } from "../components/SpeakersTab";
import { StageList } from "../components/StageList";
import { Timeline } from "../components/Timeline";
import { Transcript } from "../components/Transcript";
import { clock, date, FILES, language, plural, STAGES } from "../lib/format";
import { useNewPlayer } from "../lib/player";

export function RecordingPage() {
  const id = useParams().id!;
  const { data: recording, error } = useRecording(id);
  // A failed poll is not a failed analysis: keep what is on screen and try again on the next one.
  if (error && !recording) return <ErrorPage error={error} />;
  if (!recording) return null;
  if (recording.status === "done") return <Finished key={id} recording={recording} />;
  return isActive(recording) ? <InProgress recording={recording} /> : <Failed recording={recording} />;
}

function Header({ recording, meta, children, icon = false, deleteLabel }: {
  recording: Recording;
  meta: string;
  children?: ReactNode;
  icon?: boolean;
  deleteLabel: string;
}) {
  const [deleting, setDeleting] = useState(false);
  const navigate = useNavigate();
  return (
    <div className="page-head">
      <title>{`${recording.title} · Diarize`}</title>
      <div><h1>{recording.title}</h1><p className="meta">{meta}</p></div>
      <div className="head-actions">
        {!icon && <button className="btn" onClick={() => setDeleting(true)}>{deleteLabel}</button>}
        {children}
        {icon && (
          <button className="icon-btn" aria-label={deleteLabel} title={deleteLabel} onClick={() => setDeleting(true)}><Icon name="trash" /></button>
        )}
      </div>
      {deleting && <DeleteRecording recording={recording} onClose={() => setDeleting(false)} onDeleted={() => navigate("/grabaciones")} />}
    </div>
  );
}

function InProgress({ recording }: { recording: Recording }) {
  const running = recording.stages.find((s) => s.status === "running");
  return (
    <div className="page">
      <Header recording={recording} meta={`Analizando ${recording.filename}`} deleteLabel="Cancelar análisis" />
      <StageList stages={recording.stages} />
      <p className="sr" role="status">{running ? STAGES[running.id].name : "En cola"}</p>
      <p className="hint">Puedes salir de esta página: el análisis seguirá en marcha.</p>
    </div>
  );
}

const Failed = ({ recording }: { recording: Recording }) => (
  <div className="page">
    <Header recording={recording} meta={`${recording.filename}, ${date(recording.created_at)}`} deleteLabel="Eliminar">
      <Link className="btn btn-primary" to="/">Subir otro archivo</Link>
    </Header>
    <div className="notice error-notice" role="alert">
      <Icon name="alert" />
      <div><strong>No se pudo analizar la grabación</strong><p>{recording.error}</p></div>
    </div>
    <StageList stages={recording.stages} />
  </div>
);

function Finished({ recording }: { recording: Recording }) {
  const result = useResult(recording.id);
  const system = useSystem();
  const error = result.error ?? system.error;
  if (error) return <ErrorPage error={error} />;
  if (!result.data || !system.data) return null;
  return <ResultView recording={recording} result={result.data} system={system.data} />;
}

function ResultView({ recording, result, system }: {
  recording: Recording;
  result: Result;
  system: System;
}) {
  const player = useNewPlayer(api.audioUrl(recording.id), result.duration_s);
  if (!player) return null;
  const meta = [
    clock(result.duration_s), language(result.language),
    plural(result.speakers.length, "hablante", "hablantes"), date(recording.created_at),
  ].join(", ");
  return (
    <div className="page wide">
      <Header recording={recording} meta={meta} icon deleteLabel="Eliminar grabación">
        <Downloads id={recording.id} files={result.files} />
      </Header>
      <PlayerBar player={player} result={result} />
      <Timeline player={player} result={result} />
      <Tabs
        items={[
          ["Transcripción", (
            <div className="columns">
              <Transcript player={player} result={result} threshold={system.low_confidence} />
              <SpeakerPanel id={recording.id} speakers={result.speakers} />
            </div>
          )],
          ["Hablantes", <SpeakersTab result={result} hasProfile={system.features.attributes} />],
        ]}
      />
    </div>
  );
}

function Downloads({ id, files }: { id: string; files: string[] }) {
  const menu = useRef<HTMLDetailsElement>(null);
  const close = () => { if (menu.current) menu.current.open = false; };
  return (
    <details
      className="menu" ref={menu}
      onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) close(); }}
      onKeyDown={(e) => { if (e.key === "Escape") { close(); menu.current?.querySelector("summary")?.focus(); } }}
    >
      <summary className="btn"><Icon name="download" />Descargar</summary>
      <div className="menu-items">
        {Object.entries(FILES).filter(([name]) => files.includes(name)).map(([name, label]) => (
          <a key={name} href={api.fileUrl(id, name)} download={name} onClick={close}>{label}</a>
        ))}
      </div>
    </details>
  );
}

function Tabs({ items }: { items: [string, ReactNode][] }) {
  const [selected, setSelected] = useState(0);
  const list = useRef<HTMLDivElement>(null);
  const onKeyDown = (e: KeyboardEvent) => {
    const move = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!move) return;
    const next = (selected + move + items.length) % items.length;
    setSelected(next);
    (list.current?.children[next] as HTMLElement).focus();
  };
  return (
    <>
      <div className="tabs" role="tablist" ref={list} onKeyDown={onKeyDown}>
        {items.map(([name], i) => (
          <button
            key={name} role="tab" id={`tab-${i}`} aria-controls={`panel-${i}`} aria-selected={i === selected}
            tabIndex={i === selected ? 0 : -1} onClick={() => setSelected(i)}
          >
            {name}
          </button>
        ))}
      </div>
      {items.map(([name, content], i) => (
        <div key={name} role="tabpanel" id={`panel-${i}`} aria-labelledby={`tab-${i}`} hidden={i !== selected}>{content}</div>
      ))}
    </>
  );
}
