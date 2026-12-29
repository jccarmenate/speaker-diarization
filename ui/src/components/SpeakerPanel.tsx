import { useState, type FormEvent } from "react";
import { useRenameSpeaker } from "../api/queries";
import type { Speaker } from "../api/types";
import { defaultName, duration, percent, speakerName } from "../lib/format";
import { Icon } from "./Icon";
import { colorOf } from "./SpeakerTag";

export const SpeakerPanel = ({ id, speakers }: { id: string; speakers: Speaker[] }) => (
  <aside className="card speakers">
    <h2>Hablantes</h2>
    <ul>{speakers.map((s) => <SpeakerRow key={s.label} id={id} speaker={s} />)}</ul>
    <p className="hint">Ponles nombre para reconocerlos en toda la grabación.</p>
  </aside>
);

function SpeakerRow({ id, speaker }: { id: string; speaker: Speaker }) {
  const [editing, setEditing] = useState(false);
  const rename = useRenameSpeaker(id);
  const { speaking_time_s, speaking_share } = speaker.style;

  if (editing) {
    const save = (e: FormEvent<HTMLFormElement>) => {
      e.preventDefault();
      const name = String(new FormData(e.currentTarget).get("name")).trim() || null;
      rename.mutate({ label: speaker.label, name }, { onSuccess: () => setEditing(false) });
    };
    return (
      <li>
        <form className="rename" onSubmit={save} onKeyDown={(e) => e.key === "Escape" && setEditing(false)}>
          <input
            name="name" aria-label="Nombre" maxLength={80} autoFocus
            defaultValue={speaker.name ?? ""} placeholder={speaker.identity?.subject ?? defaultName(speaker.label)}
          />
          <button className="icon-btn" aria-label="Guardar nombre" disabled={rename.isPending}><Icon name="check" /></button>
          <button type="button" className="icon-btn" aria-label="Cancelar" onClick={() => setEditing(false)}><Icon name="close" /></button>
        </form>
        {rename.error && <p className="error" role="alert">{rename.error.message}</p>}
      </li>
    );
  }
  return (
    <li style={colorOf(speaker.label)}>
      <div className="who">
        <i className="dot" /><strong>{speakerName(speaker)}</strong>
        <button className="icon-btn" aria-label={`Cambiar el nombre de ${speakerName(speaker)}`} title="Cambiar nombre" onClick={() => setEditing(true)}>
          <Icon name="pencil" />
        </button>
      </div>
      <div className="share" aria-hidden="true"><i style={{ width: percentWidth(speaking_share) }} /></div>
      <span className="hint">{duration(speaking_time_s)}, {percent(speaking_share)} del habla</span>
    </li>
  );
}

const percentWidth = (share: number) => `${100 * share}%`;
