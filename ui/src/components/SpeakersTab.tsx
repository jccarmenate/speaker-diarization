import type { Result, Style } from "../api/types";
import { ATTRIBUTES, attributeValue, clock, decimal, duration, integer, percent, speakerName, STAGES } from "../lib/format";
import { colorOf, SpeakerTag } from "./SpeakerTag";

export const SpeakersTab = ({ result, hasProfile }: { result: Result; hasProfile: boolean }) => (
  <div className="stack">
    <Dynamics result={result} />
    <VoiceProfiles result={result} available={hasProfile} />
    <Processing result={result} />
  </div>
);

const orDash = (value: number | null, format: (x: number) => string) => (value === null ? "–" : format(value));
const COLUMNS: [string, (s: Style) => string][] = [
  ["Del habla", (s) => percent(s.speaking_share)],
  ["Tiempo", (s) => duration(s.speaking_time_s)],
  ["Turnos", (s) => integer(s.turns)],
  ["Turno medio", (s) => orDash(s.mean_turn_s, duration)],
  ["Interrupciones", (s) => integer(s.interruptions)],
  ["Palabras", (s) => integer(s.words)],
  ["Palabras/min", (s) => orDash(s.words_per_minute, integer)],
  ["Pausas", (s) => integer(s.pauses)],
  ["Pausa media", (s) => orDash(s.mean_pause_s, duration)],
];

function Dynamics({ result: { speakers } }: { result: Result }) {
  const summary = speakers.map((s) => `${speakerName(s)} ${percent(s.style.speaking_share)}`).join(", ");
  return (
    <section className="card">
      <h2>Dinámica de la conversación</h2>
      <div className="split" role="img" aria-label={`Reparto del habla: ${summary}`}>
        {speakers.filter((s) => s.style.speaking_share > 0).map((s) => (
          <i key={s.label} style={{ ...colorOf(s.label), flexGrow: s.style.speaking_share }} title={`${speakerName(s)}: ${percent(s.style.speaking_share)}`} />
        ))}
      </div>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Hablante</th>{COLUMNS.map(([name]) => <th key={name} className="num">{name}</th>)}</tr></thead>
          <tbody>
            {speakers.map((s) => (
              <tr key={s.label}>
                <th scope="row"><SpeakerTag speaker={s} /></th>
                {COLUMNS.map(([name, value]) => <td key={name} className="num">{value(s.style)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="hint">
        Las palabras y pausas dependen de la transcripción. Una interrupción es empezar a hablar mientras otra persona tiene el turno.
      </p>
    </section>
  );
}

function VoiceProfiles({ result, available }: { result: Result; available: boolean }) {
  const profiled = result.speakers.filter((s) => s.attributes);
  if (!profiled.length) {
    return (
      <section className="card">
        <h2>Perfil de voz</h2>
        <p className="none">
          {available
            ? "No se estimó el perfil de voz de esta grabación."
            : "El perfil de voz (voz, edad y acento aproximados) todavía no está disponible."}
        </p>
      </section>
    );
  }
  return (
    <section className="card">
      <h2>Perfil de voz</h2>
      <p className="lede">
        Estimaciones a partir de cómo suena la voz. Pueden equivocarse y no describen a la persona.
        {!result.attributes_calibrated && " Las probabilidades no están calibradas: sirven para ordenar, no como porcentajes."}
      </p>
      <div className="profiles">
        {profiled.map((s) => {
          const { distributions, estimates } = s.attributes!;
          return (
            <article key={s.label}>
              <h3><SpeakerTag speaker={s} /></h3>
              {Object.entries(distributions).map(([attribute, values]) => (
                <div key={attribute} className="distribution">
                  <h4>
                    {ATTRIBUTES[attribute] ?? attribute}
                    {attribute === "age_group" && estimates.age_years !== undefined && (
                      <span className="hint">en torno a {integer(estimates.age_years)} años</span>
                    )}
                  </h4>
                  <dl>
                    {Object.entries(values).map(([value, p]) => (
                      <div key={value}>
                        <dt>{attributeValue(attribute, value)}</dt>
                        <dd><span className="meter"><i style={{ width: `${100 * p}%` }} /></span><span>{percent(p)}</span></dd>
                      </div>
                    ))}
                  </dl>
                </div>
              ))}
            </article>
          );
        })}
      </div>
    </section>
  );
}

function Processing({ result: { stages, rtf, duration_s } }: { result: Result }) {
  const total = stages.reduce((sum, s) => sum + (s.seconds ?? 0), 0);
  return (
    <section className="card narrow">
      <h2>Tiempo de procesamiento</h2>
      <table>
        <tbody>
          {stages.map((s) => (
            <tr key={s.id}>
              <th scope="row">{STAGES[s.id].name}</th>
              <td className="num">{s.status === "skipped" ? "No disponible" : orDash(s.seconds, duration)}</td>
            </tr>
          ))}
        </tbody>
        <tfoot><tr><th scope="row">Total</th><td className="num">{duration(total)}</td></tr></tfoot>
      </table>
      {rtf !== null && <p className="hint">{decimal(rtf)} segundos de cálculo por cada segundo de audio ({clock(duration_s)}).</p>}
    </section>
  );
}
