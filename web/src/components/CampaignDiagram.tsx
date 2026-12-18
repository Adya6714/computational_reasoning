export function CampaignDiagram() {
  return (
    <div className="campaign-diagram" role="img" aria-label="Programme track flow">
      <div className="campaign-row">
        <div className="campaign-node">
          <span className="tag">Gate</span>
          <strong>E0 competence</strong>
          <span className="muted-sm">Calibrate error band</span>
        </div>
        <span className="campaign-arrow" aria-hidden>
          →
        </span>
        <div className="campaign-node">
          <span className="tag">Paper 1</span>
          <strong>E1 → E2 triad</strong>
          <span className="muted-sm">Decode then interchange</span>
        </div>
        <span className="campaign-arrow" aria-hidden>
          →
        </span>
        <div className="campaign-node gate">
          <span className="tag">G1</span>
          <strong>Stop / go</strong>
          <span className="muted-sm">Sealed test families</span>
        </div>
        <span className="campaign-arrow" aria-hidden>
          →
        </span>
        <div className="campaign-node">
          <span className="tag">E3</span>
          <strong>Natural errors</strong>
          <span className="muted-sm">Frozen-site forecast</span>
        </div>
      </div>

      <div className="campaign-row secondary">
        <div className="campaign-node">
          <span className="tag">Paper 2</span>
          <strong>E4 → E5</strong>
          <span className="muted-sm">Cue-LoRA then attribution</span>
        </div>
        <div className="campaign-node gate">
          <span className="tag">P1 · CPU</span>
          <strong>SUPPORT</strong>
          <span className="muted-sm">History → relapse prediction</span>
        </div>
        <div className="campaign-node conditional">
          <span className="tag">Repair</span>
          <strong>E6 conditional</strong>
          <span className="muted-sm">Only if independent win</span>
        </div>
      </div>
    </div>
  );
}
