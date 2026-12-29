import { useState } from "react";
import { Link } from "react-router";
import { useRecordings } from "../api/queries";
import { ErrorPage } from "../components/ErrorPage";
import { Icon } from "../components/Icon";
import { RecordingsTable } from "../components/RecordingsTable";
import { plural } from "../lib/format";
import { fold } from "../lib/transcript";

export function LibraryPage() {
  const { data: recordings, error } = useRecordings();
  const [text, setText] = useState("");
  if (error) return <ErrorPage error={error} />;
  if (!recordings) return null;
  const query = fold(text.trim());
  return (
    <div className="page">
      <title>Grabaciones · Diarize</title>
      <div className="page-head">
        <div><h1>Grabaciones</h1><p className="meta">{plural(recordings.length, "grabación", "grabaciones")}</p></div>
        <Link className="btn btn-primary" to="/">Nuevo análisis</Link>
      </div>
      <label className="search">
        <Icon name="search" /><span className="sr">Buscar grabaciones</span>
        <input type="search" placeholder="Buscar por nombre" value={text} onChange={(e) => setText(e.target.value)} />
      </label>
      <RecordingsTable
        recordings={recordings.filter((r) => fold(`${r.title} ${r.filename}`).includes(query))}
        empty={query ? "Ninguna grabación coincide con la búsqueda." : "Todavía no hay grabaciones. Sube la primera desde «Nuevo análisis»."}
      />
    </div>
  );
}
