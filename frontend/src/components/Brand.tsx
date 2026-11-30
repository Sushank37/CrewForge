const artwork = {
  full: new URL("../assets/brand/crewforge-full.webp", import.meta.url).href,
  team: new URL("../assets/brand/crewforge-team.webp", import.meta.url).href,
  horizontal: new URL("../assets/brand/crewforge-horizontal.webp", import.meta.url).href,
  compact: new URL("../assets/brand/crewforge-v.svg", import.meta.url).href,
};

export function Brand({ variant = "horizontal", decorative = false }: {
  variant?: keyof typeof artwork;
  decorative?: boolean;
}) {
  return <img className={`brand-image brand-${variant}`} src={artwork[variant]}
    alt={decorative ? "" : "CrewForge"} />;
}
