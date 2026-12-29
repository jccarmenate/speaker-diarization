import type { Result } from "../api/types";
import { clock } from "../lib/format";
import { usePlayer, type Player } from "../lib/player";
import { Icon } from "./Icon";
import { whoTalks } from "./Timeline";

const RATES = [0.75, 1, 1.25, 1.5, 2];

export function PlayerBar({ player, result }: { player: Player; result: Result }) {
  const playing = usePlayer(player, (p) => p.playing);
  const failed = usePlayer(player, (p) => p.failed);
  const now = usePlayer(player, (p) => clock(p.time));
  const talking = usePlayer(player, (p) => whoTalks(result, p.time));
  return (
    <div className="playbar">
      <button className="play" disabled={failed} aria-label={playing ? "Pausar" : "Reproducir"} onClick={player.toggle}>
        <Icon name={playing ? "pause" : "play"} />
      </button>
      <span className="time">{now}<span className="total"> / {clock(player.total)}</span></span>
      <span className="speaking">{talking}</span>
      {failed && <span className="hint">Audio no disponible</span>}
      <select aria-label="Velocidad" disabled={failed} defaultValue={1} onChange={(e) => player.setRate(Number(e.target.value))}>
        {RATES.map((r) => <option key={r} value={r}>{String(r).replace(".", ",")}×</option>)}
      </select>
    </div>
  );
}
