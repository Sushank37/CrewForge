const paths = {
  arrow: "M5 12h14m-6-6 6 6-6 6",
  analysis: "M4 19h16M6 15l4-5 4 2 4-6",
  layers: "m12 4 8 4-8 4-8-4 8-4zm-8 8 8 4 8-4m-16 4 8 4 8-4",
  shield: "m12 3 7 3v5c0 4-3 7-7 10-4-3-7-6-7-10V6l7-3zm-3 8 2 2 4-4",
  panel: "M4 5h16v14H4zM9 5v14",
  close: "m6 6 12 12M6 18 18 6",
  sun: "M12 3v2m0 14v2M3 12h2m14 0h2M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2m-3 5a4 4 0 1 1-8 0 4 4 0 0 1 8 0z",
  moon: "M20 15A8 8 0 0 1 9 4a8 8 0 1 0 11 11z",
  lock: "M7 10h10v10H7zM9 10V7a3 3 0 0 1 6 0v3",
  copy: "M8 8h11v12H8zM5 16V4h11",
  clock: "M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0zm-8-5v5l3 2",

  plus: "M12 5v14M5 12h14",
  attach: "M8 13l6.5-6.5a3 3 0 0 1 4.2 4.2l-8 8a4.5 4.5 0 0 1-6.4-6.4l8-8",
  send: "M12 19V5m-6 6 6-6 6 6",
  stop: "M7 7h10v10H7z",
  chat: "M20 11.5a7.5 7.5 0 0 1-7.5 7.5H5l1.5-3A7.5 7.5 0 1 1 20 11.5z",
  activity: "M3 12h4l3-7 4 14 3-7h4",
  gallery: "M4 4h6v6H4zm10 0h6v6h-6zM4 14h6v6H4zm10 0h6v6h-6z",
  link: "M10 13.5l4-4m-6 6-1 1a3 3 0 0 1-4.2-4.2l4-4a3 3 0 0 1 4.2 0m2 6a3 3 0 0 0 4.2 0l4-4A3 3 0 0 0 17 6.6l-1 1",
  settings: "M4 7h16M4 17h16M8 4v6m8 4v6",
  menu: "M4 6h16M4 12h16M4 18h16",
} as const;

export function InterfaceIcon({ name }: { name: keyof typeof paths }) {
  return (
    <svg className="interface-icon" viewBox="0 0 24 24" aria-hidden="true"
      fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
      <path d={paths[name]} />
    </svg>
  );
}
