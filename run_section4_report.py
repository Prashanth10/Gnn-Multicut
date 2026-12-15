"""Assemble unified Section 4.1 & 4.2 comparison log and all paper figures (pgs 10-15).

Reads cached or freshly generated Section 4.1 (Tables 1-2) and Section 4.2
(Table 3, Depth Sweep, CCL Ablation, Meaningful Embeddings) JSON artifacts and
writes:
    - ``results/section4_paper_comparison.log``: unified formatted log matching
      the paper's table structure with side-by-side Ours vs. Paper comparisons.
    - ``results/section4_2_ablations.log`` & ``results/section4_2_results.json``
    - All paper figures in ``results/figures/``:
        * ``fig1_meaningful_embeddings.png`` (pg 2 / Section 4.2 pg 14-15)
        * ``fig13_embedding_details.png`` (Appendix G pg 27)
        * ``fig5_gcn_variants_and_depth.png`` (pg 13)
        * ``fig6_ccl_randommp.png`` (pg 13)
        * ``fig6_ccl_irismp.png`` (pg 13-14 IrisMP comparison)
        * ``fig_table1_ours_vs_paper.png`` (Section 4.1 Table 1 visual comparison)
        * ``fig_table2_scalability.png`` (Section 4.1 Table 2 scalability plot)
"""

from __future__ import annotations

from dataclasses import asdict
import json
import logging
from pathlib import Path
from typing import Any

from multicut_ablations import (
    CCLAblationTrajectory,
    DepthSweepResult,
    Table3VariantResult,
    format_table3_and_ablations_log,
    plot_fig5,
    plot_fig6,
    plot_section41_comparison_figures,
)
from multicut_benchmarks import PAPER_TABLE3_RESULTS


logger = logging.getLogger(__name__)


def assemble_complete_section4_report(
    *,
    results_dir: Path = Path("results"),
    figures_dir: Path = Path("results/figures"),
) -> Path:
    """Merge Section 4.1 & 4.2 artifacts into one unified paper comparison log & plots."""

    s41_log_path = results_dir / "section4_1_evaluation.log"
    s41_json_path = results_dir / "section4_1_results.json"
    s42_json_path = results_dir / "section4_2_results.json"

    cache_paths = [
        results_dir / "cache_table3.json",
        results_dir / "cache_depth.json",
        results_dir / "cache_ccl.json",
        results_dir / "cache_embeddings.json",
    ]
    use_caches = all(p.exists() for p in cache_paths) and (
        not s42_json_path.exists()
        or max(p.stat().st_mtime for p in cache_paths) >= s42_json_path.stat().st_mtime
    )
    if use_caches:
        t3_raw = json.loads((results_dir / "cache_table3.json").read_text(encoding="utf-8"))
        depth_raw = json.loads((results_dir / "cache_depth.json").read_text(encoding="utf-8"))
        ccl_raw = json.loads((results_dir / "cache_ccl.json").read_text(encoding="utf-8"))
        emb_summary: dict[str, Any] = json.loads(
            (results_dir / "cache_embeddings.json").read_text(encoding="utf-8")
        )
    else:
        s42_raw = json.loads(s42_json_path.read_text(encoding="utf-8"))
        t3_raw = s42_raw["table3"]
        depth_raw = s42_raw["depth_ablation"]
        ccl_raw = s42_raw["ccl_ablations"]
        emb_summary = s42_raw["meaningful_embeddings"]

    table3_results = [Table3VariantResult(**item) for item in t3_raw]
    depth_result = DepthSweepResult(**depth_raw)
    ccl_trajs = [CCLAblationTrajectory(**item) for item in ccl_raw]

    # Generate all paper figures
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_paths: list[Path] = [
        Path(emb_summary["fig1_path"]),
        Path(emb_summary["fig13_path"]),
    ]
    fig_paths.append(plot_fig5(table3_results, depth_result, figures_dir / "fig5_gcn_variants_and_depth.png"))
    for traj in ccl_trajs:
        slug = traj.dataset_name.lower()
        fig_paths.append(plot_fig6(traj, figures_dir / f"fig6_ccl_{slug}.png"))
    if s41_json_path.exists():
        f_t1, f_t2 = plot_section41_comparison_figures(s41_json_path, figures_dir)
        fig_paths.extend([f_t1, f_t2])

    s42_report = (
        "Section 4.2 Ablation Studies & Meaningful Embeddings — Jung & Keuper (2022) arXiv:2204.01366v1 (pgs 12-15)\n\n"
        + format_table3_and_ablations_log(table3_results, depth_result, ccl_trajs, emb_summary)
        + "\n"
    )
    (results_dir / "section4_2_ablations.log").write_text(s42_report, encoding="utf-8")
    (results_dir / "section4_2_results.json").write_text(
        json.dumps(
            {
                "meaningful_embeddings": emb_summary,
                "table3": [asdict(r) for r in table3_results],
                "paper_table3": PAPER_TABLE3_RESULTS,
                "depth_ablation": asdict(depth_result),
                "ccl_ablations": [asdict(t) for t in ccl_trajs],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    s41_text = s41_log_path.read_text(encoding="utf-8") if s41_log_path.exists() else "(Section 4.1 log not yet generated)\n"

    master_lines = [
        "#" * 132,
        f"{'COMPLETE SECTION 4 (4.1 & 4.2, pgs 10-15) EVALUATION & PAPER COMPARISON LOG':^132}",
        f"{'Jung & Keuper (2022): Learning to solve Minimum Cost Multicuts efficiently using Edge-Weighted GCNs (arXiv:2204.01366v1)':^132}",
        "#" * 132,
        "",
        s41_text.rstrip(),
        "",
        "#" * 132,
        "",
        s42_report.rstrip(),
        "",
        "-" * 132,
        "Generated Figures:",
        *[f"  - {p}" for p in fig_paths],
        "-" * 132,
        "",
    ]
    master_path = results_dir / "section4_paper_comparison.log"
    master_path.write_text("\n".join(master_lines), encoding="utf-8")
    logger.info("[Report] Saved unified comparison log to '%s'", master_path)
    return master_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    out = assemble_complete_section4_report()
    print(f"Master report written to: {out}")
