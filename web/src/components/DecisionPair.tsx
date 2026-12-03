import { ILLUSTRATIVE_LABEL } from "@/data/rqs";

export function DecisionPair({
  setup,
  rel,
  irr,
  takeaway,
}: {
  setup: string[];
  rel: { title: string; evidence: string; nextAction: string };
  irr: { title: string; evidence: string; nextAction: string };
  takeaway: string;
}) {
  return (
    <div className="decision-pair">
      <div className="illustrative-label">{ILLUSTRATIVE_LABEL}</div>
      <ul className="decision-setup">
        {setup.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
      <div className="decision-grid">
        <div className="card static decision-side">
          <div className="tag">REL</div>
          <h3>{rel.title}</h3>
          <p>{rel.evidence}</p>
          <div className="decision-next">
            <div className="tag">Justified next action</div>
            <p className="!mb-0">{rel.nextAction}</p>
          </div>
        </div>
        <div className="card static decision-side">
          <div className="tag">IRR</div>
          <h3>{irr.title}</h3>
          <p>{irr.evidence}</p>
          <div className="decision-next">
            <div className="tag">Justified next action</div>
            <p className="!mb-0">{irr.nextAction}</p>
          </div>
        </div>
      </div>
      <p className="decision-takeaway">{takeaway}</p>
    </div>
  );
}
