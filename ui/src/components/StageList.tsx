import type { Stage } from "../api/types";
import { duration, STAGES } from "../lib/format";
import { Icon } from "./Icon";

const MARK = { done: "check", skipped: "minus", failed: "close", pending: null, running: null } as const;

export function StageList({ stages }: { stages: Stage[] }) {
  const failed = stages.some((s) => s.status === "failed");
  const state = (s: Stage) => {
    if (s.status === "done") return s.seconds === null ? "Hecho" : duration(s.seconds);
    if (s.status === "pending") return failed ? "No se ejecutó" : "Pendiente";
    return { running: "En curso", skipped: "No disponible", failed: "Falló" }[s.status];
  };
  return (
    <ol className="card stages">
      {stages.map((s) => {
        const mark = MARK[s.status];
        return (
          <li key={s.id} className={`stage ${s.status}`} aria-current={s.status === "running" ? "step" : undefined}>
            <span className="mark">{mark && <Icon name={mark} />}</span>
            <div><strong>{STAGES[s.id].name}</strong><span className="hint">{STAGES[s.id].detail}</span></div>
            <span className="state">{state(s)}</span>
          </li>
        );
      })}
    </ol>
  );
}
