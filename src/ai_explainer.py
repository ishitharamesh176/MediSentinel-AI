"""Explainable AI and template decision-summary module for MediSentinel AI.

Summarizes calculated outputs from forecasting, stockout, expiry, redistribution,
procurement, and crisis simulation modules. Never invents quantities, never
approves transfers, and always provides a deterministic template-based summary
when no external LLM API key is configured.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.crisis_simulator import CrisisSimulationResult, PipelineSnapshot


@dataclass
class ExplainerReport:
    """Structured explanation report grounded strictly in Python calculations."""

    mode: str
    disclaimer: str
    sections: dict[str, str]
    summary_markdown: str
    grounded_facts: dict[str, Any]


def extract_grounded_facts(
    result: CrisisSimulationResult | None = None,
    snapshot: PipelineSnapshot | None = None,
) -> dict[str, Any]:
    """Extract strictly calculated facts from Python analytics outputs."""
    if result is not None:
        active_snapshot = result.crisis
        baseline_snapshot = result.baseline
        scenario = result.scenario
        comparison = result.comparison_metrics
        delayed_df = result.delayed_delivery_impacts
        recalled_df = result.recalled_batches
    elif snapshot is not None:
        active_snapshot = snapshot
        baseline_snapshot = None
        scenario = None
        comparison = {}
        delayed_df = pd.DataFrame()
        recalled_df = pd.DataFrame()
    else:
        raise ValueError("Provide either a CrisisSimulationResult or a PipelineSnapshot.")

    stockout_df = active_snapshot.stockout
    hosp_summary = active_snapshot.hospital_summary
    recs_df = active_snapshot.redistribution.recommendations
    donor_df = active_snapshot.redistribution.donor_verification
    recv_cov_df = active_snapshot.redistribution.receiver_coverage
    proc_df = active_snapshot.procurement

    # 1. Hospitals at greatest risk
    at_risk_hospitals = hosp_summary[
        (hosp_summary["critical_count"] > 0) | (hosp_summary["high_count"] > 0)
    ].head(5)
    top_hospitals = [
        {
            "hospital_id": str(r.hospital_id),
            "hospital_name": str(r.hospital_name),
            "critical_count": int(r.critical_count),
            "high_count": int(r.high_count),
            "min_days_of_cover": None if not np.isfinite(r.min_days_of_cover) else round(float(r.min_days_of_cover), 2),
        }
        for r in at_risk_hospitals.itertuples(index=False)
    ]

    # 2. Affected medicines (CRITICAL or HIGH)
    affected_meds_df = stockout_df[stockout_df["risk_level"].isin(["CRITICAL", "HIGH"])].head(10)
    affected_medicines = [
        {
            "hospital_id": str(r.hospital_id),
            "hospital_name": str(r.hospital_name),
            "medicine_id": str(r.medicine_id),
            "medicine_name": str(r.medicine_name),
            "risk_level": str(r.risk_level),
            "usable_stock": int(r.usable_stock),
            "predicted_daily_demand": round(float(r.predicted_daily_demand), 2),
            "days_of_cover": round(float(r.days_of_cover), 2) if np.isfinite(r.days_of_cover) else None,
            "estimated_stockout_date": r.estimated_stockout_date,
        }
        for r in affected_meds_df.itertuples(index=False)
    ]

    # 3. Redistribution proposals
    top_transfers = [
        {
            "recommendation_id": str(r.recommendation_id),
            "medicine_name": str(r.medicine_name),
            "from_hospital": str(r.from_hospital_name),
            "to_hospital": str(r.to_hospital_name),
            "batch_id": str(r.batch_id),
            "batch_expiry_date": str(r.batch_expiry_date),
            "recommended_qty": int(r.recommended_qty),
            "transit_hours": float(r.transit_hours),
            "donor_usable_after": int(r.donor_usable_after),
            "donor_safety_stock": int(r.donor_safety_stock),
            "reasoning": str(r.reasoning),
        }
        for r in recs_df.head(6).itertuples(index=False)
    ]

    # 4. Non-donors (why hospitals cannot donate stock)
    blocked_donors_df = donor_df[donor_df["max_transferable_qty"] == 0].head(6)
    non_donors = [
        {
            "hospital_id": str(r.hospital_id),
            "hospital_name": str(r.hospital_name),
            "medicine_name": str(r.medicine_name),
            "usable_stock": int(r.usable_stock),
            "donor_safety_stock": int(r.donor_safety_stock),
            "safety_buffer_days": int(r.safety_buffer_days),
        }
        for r in blocked_donors_df.itertuples(index=False)
    ]

    # 5. Remaining shortages after redistribution
    remaining_shortages_df = (
        recv_cov_df[recv_cov_df["remaining_shortage_qty"] > 0]
        if not recv_cov_df.empty
        else pd.DataFrame()
    )
    remaining_shortages = [
        {
            "hospital_name": str(r.hospital_name),
            "medicine_name": str(r.medicine_name),
            "initial_deficit_qty": int(r.initial_deficit_qty),
            "proposed_inbound_qty": int(r.proposed_inbound_qty),
            "remaining_shortage_qty": int(r.remaining_shortage_qty),
            "coverage_status": str(r.coverage_status),
        }
        for r in remaining_shortages_df.head(8).itertuples(index=False)
    ]

    # 6. Procurement reasons
    top_procurement = [
        {
            "procurement_id": str(r.procurement_id),
            "hospital_name": str(r.hospital_name),
            "medicine_name": str(r.medicine_name),
            "remaining_shortage_qty": int(r.remaining_shortage_qty),
            "recommended_order_qty": int(r.recommended_order_qty),
            "supplier_name": str(r.supplier_name),
            "expected_delivery_date": r.expected_delivery_date,
            "explanation": str(r.explanation),
        }
        for r in proc_df.head(6).itertuples(index=False)
    ]

    # 7. Crisis deltas vs baseline
    crisis_changes: dict[str, Any] = {}
    if scenario is not None and baseline_snapshot is not None:
        crisis_changes = {
            "scenario_active": scenario.is_active(),
            "demand_surge_pct": float(scenario.demand_surge_pct),
            "transport_delay_hours": float(scenario.effective_transport_delay_hours()),
            "supplier_delay_days": int(scenario.effective_supplier_delay_days()),
            "recalled_medicine_id": scenario.recalled_medicine_id,
            "recalled_batch_id": scenario.recalled_batch_id,
            "recalled_units": int(recalled_df["quantity"].sum()) if not recalled_df.empty else 0,
            "metric_deltas": comparison,
            "delayed_delivery_impacts_count": int(len(delayed_df)),
            "delayed_delivery_impacts": [
                {
                    "impact_type": str(r.impact_type),
                    "hospital_name": str(r.hospital_name),
                    "medicine_name": str(r.medicine_name),
                    "detail": str(r.detail),
                }
                for r in delayed_df.head(6).itertuples(index=False)
            ],
        }

    return {
        "metrics": active_snapshot.metrics,
        "hospitals_at_greatest_risk": top_hospitals,
        "affected_medicines": affected_medicines,
        "redistribution_proposals": top_transfers,
        "non_donor_examples": non_donors,
        "remaining_shortages_after_redistribution": remaining_shortages,
        "procurement_recommendations": top_procurement,
        "crisis_vs_baseline": crisis_changes,
    }


def build_template_explanation(facts: dict[str, Any]) -> dict[str, str]:
    """Generate a deterministic, beginner-readable explanation from grounded facts."""
    # 1. Hospitals at greatest risk
    risk_hospitals = facts.get("hospitals_at_greatest_risk", [])
    if risk_hospitals:
        hosp_lines = [
            f"- **{h['hospital_name']}** (`{h['hospital_id']}`): "
            f"{h['critical_count']} CRITICAL, {h['high_count']} HIGH risk medicines "
            f"(lowest cover: {h['min_days_of_cover']} days)."
            for h in risk_hospitals
        ]
        risk_text = "\n".join(hosp_lines)
    else:
        risk_text = "No hospitals currently have CRITICAL or HIGH shortage items."

    # 2. Affected medicines
    meds = facts.get("affected_medicines", [])
    if meds:
        med_lines = [
            f"- **{m['medicine_name']}** at **{m['hospital_name']}**: "
            f"`{m['risk_level']}` — {m['usable_stock']} usable units at "
            f"{m['predicted_daily_demand']}/day ({m['days_of_cover']}d cover, "
            f"est. stockout {m['estimated_stockout_date']})."
            for m in meds[:6]
        ]
        med_text = "\n".join(med_lines)
    else:
        med_text = "All medicines are currently above CRITICAL/HIGH shortage thresholds."

    # 3. Why redistribution proposals were generated
    transfers = facts.get("redistribution_proposals", [])
    if transfers:
        tr_lines = [
            f"- **{t['recommendation_id']}**: Move **{t['recommended_qty']}** units of "
            f"**{t['medicine_name']}** from {t['from_hospital']} to {t['to_hospital']} "
            f"(batch `{t['batch_id']}`, expires {t['batch_expiry_date']}, transit {t['transit_hours']}h; "
            f"donor keeps {t['donor_usable_after']} >= {t['donor_safety_stock']} safety stock)."
            for t in transfers[:5]
        ]
        redist_text = "\n".join(tr_lines)
    else:
        redist_text = (
            "No feasible redistribution proposals were generated because no donor had surplus "
            "above its safety buffer or routes could not arrive before estimated stockout."
        )

    # 4. Why particular hospitals cannot donate stock
    non_donors = facts.get("non_donor_examples", [])
    if non_donors:
        nd_lines = [
            f"- **{d['hospital_name']}** cannot donate **{d['medicine_name']}**: "
            f"usable stock ({d['usable_stock']}) does not exceed its {d['safety_buffer_days']}-day "
            f"safety buffer ({d['donor_safety_stock']} units)."
            for d in non_donors[:4]
        ]
        non_donor_text = "\n".join(nd_lines)
    else:
        non_donor_text = "All evaluated hospital-medicine pairs hold stock above their safety buffer."

    # 5. Shortages remaining after redistribution
    rem_short = facts.get("remaining_shortages_after_redistribution", [])
    if rem_short:
        rem_lines = [
            f"- **{r['hospital_name']}** — **{r['medicine_name']}**: initial deficit "
            f"{r['initial_deficit_qty']}, covered {r['proposed_inbound_qty']} via transfers, "
            f"**{r['remaining_shortage_qty']} units remaining** (`{r['coverage_status']}`)."
            for r in rem_short
        ]
        rem_text = "\n".join(rem_lines)
    else:
        rem_text = (
            "All CRITICAL/HIGH shortage deficits identified for immediate redistribution were fully "
            "covered by proposed inter-hospital transfers."
        )

    # 6. Why procurement is required
    procs = facts.get("procurement_recommendations", [])
    metrics = facts.get("metrics", {})
    if procs:
        proc_lines = [
            f"- **{p['procurement_id']}** ({p['hospital_name']} — {p['medicine_name']}): "
            f"order **{p['recommended_order_qty']}** units via {p['supplier_name']} "
            f"(ETA {p['expected_delivery_date']}) — {p['explanation']}"
            for p in procs[:5]
        ]
        proc_header = (
            f"Across the planning horizon, **{metrics.get('remaining_shortage_units', 0):,}** net shortage units "
            f"remain after redistribution, requiring **{metrics.get('recommended_order_units', 0):,}** ordered units "
            f"(including supplier MOQs, est. **${metrics.get('estimated_procurement_cost_usd', 0.0):,.2f}**):\n"
        )
        proc_text = proc_header + "\n".join(proc_lines)
    else:
        proc_text = "No external procurement is required over the selected planning horizon."

    # 7. Crisis impact vs baseline
    crisis_info = facts.get("crisis_vs_baseline", {})
    if crisis_info and crisis_info.get("scenario_active"):
        deltas = crisis_info.get("metric_deltas", {})
        crit_d = deltas.get("critical_shortages", {})
        red_d = deltas.get("units_redistributed", {})
        proc_d = deltas.get("recommended_order_units", {})
        waste_d = deltas.get("projected_wastage_units", {})

        bullets = [
            f"- **Active Stressors:** Demand surge `+{crisis_info['demand_surge_pct']:.0f}%`, "
            f"transport delay `+{crisis_info['transport_delay_hours']:.1f}h`, "
            f"supplier delay `+{crisis_info['supplier_delay_days']}d`, "
            f"recalled units `{crisis_info['recalled_units']:,}`.",
            f"- **Critical Shortages:** {crit_d.get('baseline', 0)} -> **{crit_d.get('crisis', 0)}** "
            f"(`{crit_d.get('delta', 0):+d}`).",
            f"- **Units Redistributed:** {red_d.get('baseline', 0):,} -> **{red_d.get('crisis', 0):,}** "
            f"(`{red_d.get('delta', 0):+d}`).",
            f"- **Recommended Procurement:** {proc_d.get('baseline', 0):,} -> **{proc_d.get('crisis', 0):,}** "
            f"(`{proc_d.get('delta', 0):+d}` units).",
            f"- **Projected Wastage:** {waste_d.get('baseline', 0):.2f} -> **{waste_d.get('crisis', 0):.2f}** units.",
        ]
        delayed_impacts = crisis_info.get("delayed_delivery_impacts", [])
        if delayed_impacts:
            bullets.append(
                f"- **Delayed Delivery Alerts ({crisis_info.get('delayed_delivery_impacts_count', 0)}):** "
                + "; ".join(f"{d['hospital_name']} ({d['medicine_name']}): {d['detail']}" for d in delayed_impacts[:3])
            )
        crisis_text = "\n".join(bullets)
    else:
        crisis_text = "Baseline mode active (no crisis stressors applied)."

    return {
        "Hospitals at Greatest Risk": risk_text,
        "Affected Medicines": med_text,
        "Why Redistribution Proposals Were Generated": redist_text,
        "Why Other Hospitals Cannot Donate": non_donor_text,
        "Shortages Remaining After Redistribution": rem_text,
        "Why Procurement Is Required": proc_text,
        "Crisis Impact vs. Baseline": crisis_text,
    }


def _try_gemini_narrative(
    facts: dict[str, Any],
    api_key: str,
    model_name: str = "gemini-2.0-flash",
    timeout_seconds: int = 12,
) -> str | None:
    """Optionally ask Gemini API to narrate grounded Python facts (never inventing numbers)."""
    prompt = (
        "You are an explainable healthcare supply-chain briefing assistant for MediSentinel AI. "
        "Summarize ONLY the verified Python calculation results provided in JSON below. "
        "Do NOT invent any stock quantities, dates, hospitals, or recommendations, and state clearly "
        "that all proposals require human approval and crisis outputs are hypothetical simulations.\n\n"
        "Cover: (1) highest-risk hospitals and affected medicines, (2) why redistribution was proposed "
        "and why non-donors were blocked by safety buffers, (3) remaining shortages & procurement, and "
        "(4) how the crisis changed the baseline.\n\n"
        f"VERIFIED_FACTS_JSON:\n{json.dumps(facts, indent=2, default=str)}"
    )
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        f"?key={api_key}"
    )
    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 700},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url=url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(str(p.get("text", "")) for p in parts).strip()
            return text or None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, ValueError):
        return None
    return None


def generate_decision_explanation(
    result: CrisisSimulationResult | None = None,
    snapshot: PipelineSnapshot | None = None,
    use_llm: bool = False,
    api_key: str | None = None,
) -> ExplainerReport:
    """Build an explainable summary grounded strictly in calculated Python outputs.

    Always falls back cleanly to the deterministic template explainer when no API
    key is configured or when an external LLM call is unavailable.
    """
    facts = extract_grounded_facts(result=result, snapshot=snapshot)
    sections = build_template_explanation(facts)

    template_md = "\n\n".join(f"### {title}\n{body}" for title, body in sections.items())
    disclaimer = (
        "Explanation Notice: Metrics above are computed deterministically by Python. "
        "This narrative only explains calculated results, does not invent quantities, "
        "and all proposed transfers or orders require human approval. Crisis outputs "
        "are hypothetical simulations, not real-world forecasts."
    )

    resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if use_llm and resolved_key:
        llm_text = _try_gemini_narrative(facts=facts, api_key=resolved_key)
        if llm_text:
            return ExplainerReport(
                mode="LLM-Assisted Narrative (Grounded in Python Results)",
                disclaimer=disclaimer,
                sections=sections,
                summary_markdown=llm_text,
                grounded_facts=facts,
            )

    return ExplainerReport(
        mode="Deterministic Template Explainer (No External API Required)",
        disclaimer=disclaimer,
        sections=sections,
        summary_markdown=template_md,
        grounded_facts=facts,
    )
