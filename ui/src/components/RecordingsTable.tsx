import { useState } from "react";
import { Link } from "react-router";
import type { Recording } from "../api/types";
import { clock, date, language, STATUS } from "../lib/format";
import { DeleteRecording } from "./DeleteRecording";
import { Icon } from "./Icon";

export function RecordingsTable({ recordings, empty }: { recordings: Recording[]; empty: string }) {
  const [deleting, setDeleting] = useState<Recording | null>(null);
  return (
    <section className="card flush">
      <div className="table-wrap">
        <table className="recordings">
          <thead>
            <tr>
              <th>Grabación</th><th className="num">Duración</th><th className="num">Hablantes</th>
              <th>Idioma</th><th>Estado</th><th>Fecha</th><th><span className="sr">Acciones</span></th>
            </tr>
          </thead>
          <tbody>
            {recordings.map((r) => {
              const blank = r.summary ? "" : "blank"; // hidden on phones
              return (
                <tr key={r.id}>
                  <td><Link to={`/g/${encodeURIComponent(r.id)}`}>{r.title}</Link><small>{r.filename}</small></td>
                  <td className={`num ${blank}`} data-label="Duración">{r.summary ? clock(r.summary.duration_s) : "–"}</td>
                  <td className={`num ${blank}`} data-label="Hablantes">{r.summary?.speakers ?? "–"}</td>
                  <td className={blank} data-label="Idioma">{r.summary ? language(r.summary.language) : "–"}</td>
                  <td data-label="Estado"><span className={`tag tag-${r.status}`}>{STATUS[r.status]}</span></td>
                  <td data-label="Fecha">{date(r.created_at)}</td>
                  <td className="actions">
                    <button className="icon-btn" aria-label={`Eliminar ${r.title}`} title="Eliminar" onClick={() => setDeleting(r)}>
                      <Icon name="trash" />
                    </button>
                  </td>
                </tr>
              );
            })}
            {!recordings.length && <tr><td colSpan={7} className="none">{empty}</td></tr>}
          </tbody>
        </table>
      </div>
      {deleting && <DeleteRecording recording={deleting} onClose={() => setDeleting(null)} />}
    </section>
  );
}
