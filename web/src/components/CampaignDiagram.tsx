export function CampaignDiagram() {
  return (
    <div className="campaign-diagram" role="img" aria-label="Campaign flow">
      <div className="campaign-row">
        <div className="campaign-node">
          <span className="tag">Campaign A</span>
          <strong>Controlled replay</strong>
          <span className="muted-sm">E1, E2A, E2B</span>
        </div>
        <span className="campaign-arrow" aria-hidden>
          →
        </span>
        <div className="campaign-node gate">
          <span className="tag">Gate</span>
          <strong>E2A stop/go</strong>
          <span className="muted-sm">First scientific gate</span>
        </div>
        <span className="campaign-arrow" aria-hidden>
          →
        </span>
        <div className="campaign-node">
          <span className="tag">Campaign B</span>
          <strong>Natural trajectories</strong>
          <span className="muted-sm">E3A, E3B</span>
        </div>
      </div>

      <div className="campaign-row secondary">
        <div className="campaign-node">
          <span className="tag">Campaign C</span>
          <strong>Controlled learning</strong>
          <span className="muted-sm">Parallel after calibration · E4, E5A, E5B</span>
        </div>
        <div className="campaign-node conditional">
          <span className="tag">Repair</span>
          <strong>Conditional</strong>
          <span className="muted-sm">E6 if Paper 1 finds a lever</span>
        </div>
      </div>
    </div>
  );
}
