import { useEffect, useRef } from "react";
import { isActive, useDeleteRecording } from "../api/queries";
import type { Recording } from "../api/types";

/** Confirmation before deleting: it also cancels an analysis that is running. */
export function DeleteRecording({ recording, onClose, onDeleted }: {
  recording: Recording;
  onClose: () => void;
  onDeleted?: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const remove = useDeleteRecording();
  const active = isActive(recording);
  useEffect(() => dialog.current?.showModal(), []);

  return (
    <dialog ref={dialog} onClose={onClose} aria-labelledby="delete-title">
      <h2 id="delete-title">{active ? "¿Cancelar el análisis?" : "¿Eliminar la grabación?"}</h2>
      <p>Se borrarán el audio y los resultados de «{recording.title}». No se puede deshacer.</p>
      {remove.error && <p className="error" role="alert">{remove.error.message}</p>}
      <div className="dialog-actions">
        <button className="btn" onClick={() => dialog.current?.close()}>{active ? "Seguir analizando" : "Cancelar"}</button>
        <button
          className="btn btn-danger"
          disabled={remove.isPending}
          onClick={() => remove.mutate(recording.id, { onSuccess: () => { dialog.current?.close(); onDeleted?.(); } })}
        >
          {active ? "Cancelar y eliminar" : "Eliminar"}
        </button>
      </div>
    </dialog>
  );
}
