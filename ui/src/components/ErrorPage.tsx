import { Link } from "react-router";

export const ErrorPage = ({ error }: { error: Error }) => (
  <section className="empty" role="alert">
    <title>No se pudo abrir · Diarize</title>
    <h1>No se pudo abrir</h1>
    <p>{error.message}</p>
    <Link className="btn" to="/grabaciones">Ver grabaciones</Link>
  </section>
);
