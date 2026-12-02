from pathlib import Path
import re
import html

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    HRFlowable,
)

OUT = Path("Experiments")
OUT.mkdir(exist_ok=True)

markdown = r"""
# Scheduler Performance and Control-Plane Benchmark Report

**Project:** Carbon-Aware Data Centre Scheduler
**Report date:** 1 December 2026
**Implementation under evaluation:** `Serving/scheduler_main.py`
**Benchmark location:** Local macOS development environment, Minikube

## 1. Executive Summary

Two component-level performance experiments were conducted to investigate the scheduler's action-space scaling and control-plane overhead.

Experiment A measured policy inference and worker-profile assignment. The four-action policy maintained a fixed output space, with a measured p99 inference time of approximately 0.070 ms. Worker-profile assignment took a median of approximately 19.6 ms for 1,000 synthetic candidates.

Experiment B measured Kubernetes API reads and Prometheus telemetry collection against the local environment. Listing all Pods had a median duration of approximately 138.9 ms. A subsequent code review identified two Pod-list calls in the placement path. These were consolidated into one shared snapshot, preserving the existing resource-accounting and queue-counting logic.

The PostgreSQL transfer-estimation benchmark did not produce valid latency measurements: both attempts rejected a network snapshot approximately 28.57 hours old, exceeding the configured 10-minute freshness limit.

The scheduler regression suite passed all 90 tests after the Pod-list optimization.

These experiments provide component-level evidence. They do not establish production-scale performance or end-to-end scheduling latency.

## 2. Experiment A: Policy and Worker-Profile Scaling

### 2.1 Setup

- Policy checkpoint: `Artifacts/dqn_online_11x4/cql_v2_initial_policy.pt`
- Policy format: `masked_double_dqn_11x4_v1`
- State dimension: 11
- Action dimension: 4
- Training steps reported by checkpoint: 0
- Inference device: CPU
- PyTorch threads: 4
- Inference iterations: 2,000
- Worker-profile candidates: 10, 100, 500 and 1,000

The policy uses a fixed four-action output space. Candidate worker count does not change the number of policy outputs. Worker-profile assignment is a separate operation.

### 2.2 Policy inference results

| Metric | Measured time |
|---|---:|
| p50 | 0.047459 ms |
| p95 | 0.057208 ms |
| p99 | 0.069675 ms |
| Mean | 0.048958 ms |

### 2.3 Worker-profile assignment results

| Synthetic candidates | Median | Minimum | Maximum |
|---:|---:|---:|---:|
| 10 | 0.552 ms | 0.466 ms | 0.758 ms |
| 100 | 1.775 ms | 1.679 ms | 1.838 ms |
| 500 | 8.714 ms | 8.584 ms | 9.697 ms |
| 1,000 | 19.642 ms | 19.237 ms | 21.985 ms |

### 2.4 Interpretation

The policy inference measurement supports the claim that the tested four-output policy is computationally inexpensive on the tested CPU environment.

Worker-profile assignment time increases with candidate count. The 1,000-candidate result is a controlled microbenchmark using synthetic candidate telemetry. It is not a measurement of a live 1,000-node Kubernetes cluster.

The checkpoint reports zero training steps. These results must not be described as evidence of online DQN training or learning during serving.

## 3. Experiment B: Control-Plane Component Measurements

### 3.1 Setup

The benchmark used read-only Kubernetes API operations, Prometheus telemetry collection and a database-backed transfer estimator.

- Repetitions: 2 per operation
- Kubernetes API timeout in benchmark: 3-second connect / 10-second read
- Eligible Ready, schedulable workers discovered: 2
- Workers: `minikube-m02` and `minikube-m03`
- Telemetry window: 12 samples per worker

The Kubernetes API timeout used by this benchmark is not currently configured on the corresponding scheduler list calls.

### 3.2 Kubernetes API results

| Operation | Run 1 | Run 2 | Median |
|---|---:|---:|---:|
| List nodes | 26.526 ms | 16.468 ms | 21.497 ms |
| List all Pods | 128.298 ms | 149.510 ms | 138.904 ms |

### 3.3 Prometheus telemetry results

| Worker | Run 1 | Run 2 | Median |
|---|---:|---:|---:|
| minikube-m02 | 78.879 ms | 31.895 ms | 55.387 ms |
| minikube-m03 | 29.964 ms | 22.678 ms | 26.321 ms |

The two worker medians sum to approximately 81.708 ms. This is an arithmetic estimate based on individual medians, not a separately measured combined scheduling operation.

### 3.4 PostgreSQL transfer-estimation result

Test route: `IN-NE` to `IN-EA`
Data size: 10,000,000 bytes

| Attempt | Elapsed time | Outcome |
|---|---:|---|
| 1 | 258.368 ms | Rejected |
| 2 | 12.254 ms | Rejected |

Both attempts failed freshness validation. The reported snapshot age was 102,853.2 seconds, approximately 28.57 hours. The estimator's maximum permitted snapshot age was 600 seconds.

These elapsed times are failure-path timings only. They must not be presented as successful network-estimation latency or transfer latency.

The freshness gate was retained. It was not weakened to make the benchmark pass.

## 4. Scheduler Optimization: Reuse of Pod Snapshot

Code inspection found that the placement path fetched all Pods once for resource accounting and then fetched all Pods again to calculate the Pending queue length.

The implementation was changed to reuse the existing `existing_pods` response for both calculations.

### Effect

- Removes one cluster-wide Pod-list API request from each placement attempt.
- Retains the existing `resource_capacity_snapshot()` calculation.
- Retains the Pending-phase queue-counting rule.
- Makes both calculations use the same Pod snapshot.
- Does not change the independent Kubernetes watch or reconciliation scan.
- Does not bypass final worker-health validation or placement safety checks.

The optimization is supported by code inspection and regression testing. A separate before-and-after end-to-end latency measurement has not been performed, so no measured latency reduction is claimed.

## 5. Regression Verification

After the optimization, the following checks were run:

- Python compilation of `Serving/scheduler_main.py`: passed.
- `INFRA/Monitoring/tests`: passed.
- `INFRA/Simulation/tests`: passed.
- `integration/tests`: passed.
- Total: **90 passed**.
- `git diff --check -- Serving/scheduler_main.py`: passed.

One environment warning was reported: urllib3 v2 detected that Python's SSL module uses LibreSSL 2.8.3 rather than OpenSSL 1.1.1 or later. It did not cause test failures.

## 6. Research Problem Assessment

### 6.1 Action-space scaling

The hierarchical design keeps the policy output space fixed at four actions, independently of worker-pool size. Experiment A provides CPU microbenchmark evidence for policy inference and separately measures worker-profile assignment.

This does not prove scaling performance on a large live distributed cluster.

### 6.2 Control-plane latency

Experiment B provides local measurements for Kubernetes API reads and Prometheus telemetry collection. Reusing the Pod snapshot removes one redundant API call in the placement path.

The complete end-to-end scheduling path has not been benchmarked. Sequential worker telemetry, database-backed network estimation, Kubernetes operations and final safety validation remain relevant sources of latency.

### 6.3 Sim-to-real safety

The scheduler contains health, resource, freshness and placement safety gates. However, the TCN training labels are synthetic, network data can become stale, and live production placement has not been validated.

The safety gap is therefore mitigated by implementation guardrails but is not fully closed by these experiments.

## 7. Limitations

1. Measurements were collected in a local development environment, not a production multi-site deployment.
2. Experiment B used only two eligible local workers.
3. Most Experiment B timings have only two repetitions and should be treated as preliminary.
4. Experiment A's larger worker pools were synthetic benchmark candidates.
5. No valid fresh PostgreSQL transfer estimate was obtained.
6. No complete end-to-end scheduling latency distribution was measured.
7. The benchmark's explicit Kubernetes request timeout is not yet configured in the scheduler's corresponding list calls.
8. The local Minikube environment does not represent five geographically independent data centres.

## 8. Defensible Research Statement

The hierarchical scheduler maintains a fixed four-action policy output space independently of worker-pool size. In a CPU microbenchmark, policy inference achieved a p99 latency of approximately 0.070 ms, while worker-profile assignment took a median of approximately 19.6 ms for 1,000 synthetic candidates. Local control-plane measurements recorded a median Kubernetes Pod-list duration of approximately 138.9 ms and Prometheus telemetry-window medians of approximately 26.3–55.4 ms across two workers. A redundant Pod-list operation was removed from the placement path, and all 90 regression tests passed after the change. Database-backed network estimation was rejected because the available network snapshot was stale. These results are component-level measurements and do not establish production-scale or end-to-end scheduling performance.

## 9. Generated Artifacts

- `Experiments/benchmark_action_scaling.py`
- `Experiments/action_scaling_results.json`
- `Experiments/action_scaling_results.csv`
- `Experiments/benchmark_control_plane.py`
- `Experiments/benchmark_performance_report.md`
- `Experiments/benchmark_performance_report.pdf`

---
**End of report**
"""

md_path = OUT / "benchmark_performance_report.md"
pdf_path = OUT / "benchmark_performance_report.pdf"

md_path.write_text(markdown.strip() + "\n", encoding="utf-8")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="ReportTitle",
    parent=styles["Title"],
    fontName="Helvetica-Bold",
    fontSize=19,
    leading=24,
    alignment=TA_CENTER,
    spaceAfter=12,
))
styles.add(ParagraphStyle(
    name="H1Custom",
    parent=styles["Heading1"],
    fontSize=15,
    leading=19,
    spaceBefore=13,
    spaceAfter=7,
    textColor=colors.HexColor("#18324b"),
))
styles.add(ParagraphStyle(
    name="H2Custom",
    parent=styles["Heading2"],
    fontSize=11.5,
    leading=15,
    spaceBefore=9,
    spaceAfter=5,
    textColor=colors.HexColor("#285477"),
))
styles.add(ParagraphStyle(
    name="BodyCustom",
    parent=styles["BodyText"],
    fontSize=9,
    leading=13,
    spaceAfter=6,
))
styles.add(ParagraphStyle(
    name="BulletCustom",
    parent=styles["BodyText"],
    fontSize=9,
    leading=12,
    leftIndent=14,
    firstLineIndent=-8,
    spaceAfter=3,
))
styles.add(ParagraphStyle(
    name="SmallCustom",
    parent=styles["BodyText"],
    fontSize=8,
    leading=10,
))

def inline_markup(value):
    parts = re.split(r"(\*\*.*?\*\*|`.*?`)", value)
    result = []
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            result.append("<b>" + html.escape(part[2:-2]) + "</b>")
        elif part.startswith("`") and part.endswith("`"):
            result.append(
                '<font name="Courier">' +
                html.escape(part[1:-1]) +
                "</font>"
            )
        else:
            result.append(html.escape(part))
    return "".join(result)

story = []
lines = markdown.strip().splitlines()
in_table = False
table_lines = []

def flush_table():
    global table_lines
    if table_lines:
        for table_line in table_lines:
            if re.match(r"^\|[\s:|-]+\|$", table_line.strip()):
                continue
            cells = [c.strip() for c in table_line.strip().strip("|").split("|")]
            story.append(Paragraph(
                " &nbsp; | &nbsp; ".join(inline_markup(c) for c in cells),
                styles["SmallCustom"],
            ))
        story.append(Spacer(1, 4))
        table_lines = []

for line in lines:
    stripped = line.strip()

    if stripped.startswith("|"):
        in_table = True
        table_lines.append(stripped)
        continue
    elif in_table:
        flush_table()
        in_table = False

    if not stripped:
        story.append(Spacer(1, 3))
    elif stripped == "---":
        story.append(HRFlowable(
            width="100%", thickness=0.6,
            color=colors.HexColor("#9aa9b5"),
            spaceBefore=5, spaceAfter=8,
        ))
    elif stripped.startswith("# "):
        story.append(Paragraph(
            inline_markup(stripped[2:]), styles["ReportTitle"]
        ))
    elif stripped.startswith("## "):
        story.append(Paragraph(
            inline_markup(stripped[3:]), styles["H1Custom"]
        ))
    elif stripped.startswith("### "):
        story.append(Paragraph(
            inline_markup(stripped[4:]), styles["H2Custom"]
        ))
    elif stripped.startswith("- "):
        story.append(Paragraph(
            "&bull; " + inline_markup(stripped[2:]),
            styles["BulletCustom"],
        ))
    elif re.match(r"^\d+\.\s", stripped):
        story.append(Paragraph(
            inline_markup(stripped),
            styles["BulletCustom"],
        ))
    else:
        story.append(Paragraph(
            inline_markup(stripped),
            styles["BodyCustom"],
        ))

if in_table:
    flush_table()

def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(18 * mm, 12 * mm, "Scheduler Performance Benchmark")
    canvas.drawRightString(
        A4[0] - 18 * mm, 12 * mm, f"Page {doc.page}"
    )
    canvas.restoreState()

doc = SimpleDocTemplate(
    str(pdf_path),
    pagesize=A4,
    rightMargin=18 * mm,
    leftMargin=18 * mm,
    topMargin=17 * mm,
    bottomMargin=20 * mm,
    title="Scheduler Performance and Control-Plane Benchmark Report",
    author="Project Benchmark Record",
)

doc.build(
    story,
    onFirstPage=add_page_number,
    onLaterPages=add_page_number,
)

print("REPORTS CREATED")
print(f"Markdown: {md_path}")
print(f"PDF:      {pdf_path}")
print(f"Markdown size: {md_path.stat().st_size:,} bytes")
print(f"PDF size:      {pdf_path.stat().st_size:,} bytes")
