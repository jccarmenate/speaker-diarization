import { useEffect, useRef } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router";

export function Layout() {
  const main = useRef<HTMLElement>(null);
  const { pathname } = useLocation();
  const shown = useRef(pathname);
  useEffect(() => {
    if (shown.current === pathname) return; // first page: leave the focus where the browser puts it
    shown.current = pathname;
    window.scrollTo(0, 0);
    main.current?.focus({ preventScroll: true });
  }, [pathname]);

  return (
    <>
      <header className="topbar">
        <Link className="brand" to="/">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <rect width="24" height="24" rx="6" />
            <path d="M7 10v4M10.3 7v10M13.7 9v6M17 11v2" />
          </svg>
          Diarize
        </Link>
        <nav aria-label="Principal">
          <NavLink to="/" end>Nuevo análisis</NavLink>
          <NavLink to="/grabaciones">Grabaciones</NavLink>
        </nav>
      </header>
      <main ref={main} tabIndex={-1}>
        <Outlet />
      </main>
    </>
  );
}
