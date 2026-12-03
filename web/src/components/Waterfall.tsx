import { waterfallLeaves, waterfallStages } from "@/data/timeline";

export function Waterfall() {
  return (
    <div className="waterfall" role="img" aria-label="Denominator waterfall">
      <ol className="waterfall-list">
        {waterfallStages.map((stage, i) => (
          <li key={stage} style={{ paddingLeft: `${i * 0.75}rem` }}>
            <span className="waterfall-stage">{stage}</span>
          </li>
        ))}
      </ol>
      <ul className="waterfall-leaves">
        {waterfallLeaves.map((leaf) => (
          <li key={leaf}>{leaf}</li>
        ))}
      </ul>
      <p className="muted-sm !mb-0">
        Labels only. No counts until runs exist.
      </p>
    </div>
  );
}
