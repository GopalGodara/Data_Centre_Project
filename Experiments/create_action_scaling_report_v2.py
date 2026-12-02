import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    HRFlowable,
    KeepTogether,
    PageBreak,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Experiments"

DATA = json.loads(
    (OUT / "action_scaling_results_v2.json").read_text(encoding="utf-8")
)

POLICY = DATA["policy_inference"]
FILTERING = DATA["candidate_filtering"]
CONFIG = DATA["configuration"]

PDF = OUT / "action_scaling_report_v2.pdf"
MD = OUT / "action_scaling_report_v2.md"
FIGURE = OUT / "action_scaling_results_v2.png"

# Restrained report palette
INK = colors.HexColor("#202B36")
MUTED = colors.HexColor("#64717D")
ACCENT = colors.HexColor("#315A78")
PALE = colors.HexColor("#EEF2F5")
GRID = colors.HexColor("#D5DDE3")
WHITE = colors.white

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="ReportTitle2",
    parent=styles["Title"],
    fontName="Helvetica-Bold",
    fontSize=20,
    leading=25,
    alignment=TA_LEFT,
    textColor=INK,
    spaceAfter=5,
))

styles.add(ParagraphStyle(
    name="Subtitle2",
    parent=styles["Normal"],
    fontName="Helvetica",
    fontSize=9,
    leading=13,
    textColor=MUTED,
    spaceAfter=8,
))

styles.add(ParagraphStyle(
    name="Section2",
    parent=styles["Heading2"],
    fontName="Helvetica-Bold",
    fontSize=12,
    leading=15,
    textColor=ACCENT,
    spaceBefore=11,
    spaceAfter=5,
    keepWithNext=True,
))

styles.add(ParagraphStyle(
    name="Body2",
    parent=styles["BodyText"],
    fontName="Helvetica",
    fontSize=9,
    leading=13,
    textColor=INK,
    spaceAfter=6,
))

styles.add(ParagraphStyle(
    name="Small2",
    parent=styles["BodyText"],
    fontName="Helvetica",
    fontSize=7.5,
    leading=10,
    textColor=MUTED,
    spaceAfter=3,
))

styles.add(ParagraphStyle(
    name="TableHeader2",
    parent=styles["BodyText"],
    fontName="Helvetica-Bold",
    fontSize=7.5,
    leading=9,
    textColor=WHITE,
))

styles.add(ParagraphStyle(
    name="TableCell2",
    parent=styles["BodyText"],
    fontName="Helvetica",
    fontSize=8,
    leading=10,
    textColor=INK,
))

styles.add(ParagraphStyle(
    name="MetricValue2",
    parent=styles["BodyText"],
    fontName="Helvetica-Bold",
    fontSize=15,
    leading=18,
    textColor=INK,
    alignment=TA_CENTER,
))

styles.add(ParagraphStyle(
    name="MetricLabel2",
    parent=styles["BodyText"],
    fontName="Helvetica",
    fontSize=7,
    leading=9,
    textColor=MUTED,
    alignment=TA_CENTER,
))

def P(text, style="Body2"):
    return Paragraph(text, styles[style])

def fmt(value, digits=3):
    return f"{value:.{digits}f}"

def page_decoration(canvas, doc):
    canvas.saveState()
    width, height = A4

    # Header rule and report identifier
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(18*mm, height - 12*mm, width - 18*mm, height - 12*mm)

    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        18*mm,
        height - 9*mm,
        "CARBON-AWARE DATA CENTRE SCHEDULER",
    )
    canvas.drawRightString(
        width - 18*mm,
        height - 9*mm,
        "EXPERIMENT A",
    )

    # Footer and page number
    canvas.line(18*mm, 12*mm, width - 18*mm, 12*mm)
    canvas.setFont("Helvetica", 7)
    canvas.drawString(
        18*mm,
        8*mm,
        "Offline benchmark report",
    )
    canvas.drawRightString(
        width - 18*mm,
        8*mm,
        f"Page {doc.page}",
    )
    canvas.restoreState()

story = []

# Title block
story.append(Spacer(1, 5*mm))
story.append(P("Policy Inference and Candidate Filtering", "ReportTitle2"))
story.append(P(
    "Experiment A · Performance evaluation of the hierarchical scheduler",
    "Subtitle2",
))
story.append(HRFlowable(
    width="100%",
    thickness=1,
    color=ACCENT,
    spaceBefore=2,
    spaceAfter=9,
))

metadata = [
    [P("<b>Project</b>", "Small2"),
     P("Carbon-Aware Data Centre Scheduler", "Small2"),
     P("<b>Evaluation</b>", "Small2"),
     P("Offline synthetic benchmark", "Small2")],
    [P("<b>Policy</b>", "Small2"),
     P("11-state / 4-action checkpoint", "Small2"),
     P("<b>Environment</b>", "Small2"),
     P("macOS · CPU inference", "Small2")],
]
meta_table = Table(
    metadata,
    colWidths=[20*mm, 61*mm, 23*mm, 61*mm],
)
meta_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), PALE),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ("TOPPADDING", (0, 0), (-1, -1), 5),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
]))
story += [meta_table, Spacer(1, 5*mm)]

# Abstract
story += [
    P("Abstract", "Section2"),
    P(
        "This experiment examines two components of the scheduler's "
        "hierarchical placement design: policy inference and candidate "
        "filtering. The saved four-action policy was evaluated over 2,000 "
        "CPU inference calls. Separately, the scheduler's worker-eligibility, "
        "resource-accounting and worker-profiling implementations were "
        "executed against synthetic candidate pools containing between "
        "10 and 1,000 workers. The policy retained its four-action output "
        "space at every candidate-pool size. Candidate-filtering time "
        "increased with pool size, reaching a median of "
        f"{FILTERING[-1]['p50_ms']:.3f} ms for 1,000 synthetic candidates. "
        "These measurements describe offline components; they are not "
        "end-to-end scheduler or live-cluster measurements."
    ),
]

# Main policy metrics
story += [
    P("1. Policy inference", "Section2"),
    P(
        "The benchmark loaded the checkpoint "
        "<font name='Courier'>"
        + escape(CONFIG["checkpoint"])
        + "</font> and called "
        "<font name='Courier'>DQNAgent.choose_action()</font> "
        "with training disabled. The input state contained 11 features and "
        "the action mask exposed four actions."
    ),
]

metric_cells = [
    [
        P(f"{POLICY['p50_ms']:.4f} ms", "MetricValue2"),
        P(f"{POLICY['p95_ms']:.4f} ms", "MetricValue2"),
        P(f"{POLICY['p99_ms']:.4f} ms", "MetricValue2"),
        P(f"{POLICY['iterations']:,}", "MetricValue2"),
    ],
    [
        P("Median latency", "MetricLabel2"),
        P("95th percentile", "MetricLabel2"),
        P("99th percentile", "MetricLabel2"),
        P("Inference calls", "MetricLabel2"),
    ],
]
metrics = Table(metric_cells, colWidths=[42*mm]*4)
metrics.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), PALE),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 8),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ("LINEBEFORE", (1, 0), (-1, -1), 0.5, WHITE),
]))
story += [
    metrics,
    Spacer(1, 3*mm),
    P(
        f"The checkpoint metadata reports {CONFIG['training_steps']} training "
        "steps. Accordingly, these results measure inference using the saved "
        "checkpoint; they do not demonstrate online learning during "
        "scheduler operation."
    ),
]

# Candidate filtering methodology
story += [
    P("2. Candidate filtering", "Section2"),
    P(
        "For each pool size, the benchmark generated Kubernetes-like node "
        "records, existing-Pod CPU and memory reservations, and 12-sample "
        "CPU/RAM telemetry windows. It then executed the following stages:"
    ),
    P(
        "<b>Worker eligibility.</b> "
        "<font name='Courier'>CarbonScheduler._is_schedulable_worker()</font> "
        "checked node readiness, worker role, schedulability and the "
        "presence of allocatable CPU and memory."
    ),
    P(
        "<b>Resource accounting.</b> "
        "<font name='Courier'>resource_capacity_snapshot()</font> "
        "calculated remaining CPU and memory after existing Pod reservations "
        "and evaluated the incoming Pod's resource fit."
    ),
    P(
        "<b>Health and load gates.</b> The benchmark applied the scheduler's "
        "health threshold, utilisation limit and resource-fit conditions "
        "using synthetic health and telemetry values."
    ),
    P(
        "<b>Worker profiling.</b> "
        "<font name='Courier'>assign_worker_profiles()</font> "
        "assigned profiles to the candidates remaining after admission."
    ),
    P(
        "One warm-up execution was excluded, followed by seven measured "
        "repetitions for each pool size. The reported filtering times cover "
        "the complete in-memory sequence above."
    ),
]

# Candidate filtering table
table_data = [[
    P("Input pool", "TableHeader2"),
    P("p50 (ms)", "TableHeader2"),
    P("p95 (ms)", "TableHeader2"),
    P("Schedulable", "TableHeader2"),
    P("Passed health /<br/>resource gates", "TableHeader2"),
    P("Profiled", "TableHeader2"),
]]

for result in FILTERING:
    c = result["counts"]
    table_data.append([
        P(f"{result['candidate_count']:,}", "TableCell2"),
        P(fmt(result["p50_ms"]), "TableCell2"),
        P(fmt(result["p95_ms"]), "TableCell2"),
        P(str(c["schedulable_workers"]), "TableCell2"),
        P(str(c["health_resource_admitted"]), "TableCell2"),
        P(str(c["profiled_candidates"]), "TableCell2"),
    ])

results_table = Table(
    table_data,
    colWidths=[22*mm, 22*mm, 22*mm, 28*mm, 39*mm, 23*mm],
    repeatRows=1,
)
results_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
    ("GRID", (0, 0), (-1, -1), 0.4, GRID),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ("TOPPADDING", (0, 0), (-1, -1), 6),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
]))

story += [
    PageBreak(),
    KeepTogether([
        results_table,
        Spacer(1, 3*mm),
    ]),
]

# Figure
if FIGURE.exists():
    story += [
        P("Figure 1. Observed benchmark times for policy inference and candidate filtering", "Small2"),
        Image(str(FIGURE), width=166*mm, height=66.4*mm),
        P(
            "The filtering plot uses the measured p50 and p95 values. "
            "The policy plot reports percentiles from the 2,000-call "
            "inference run.",
            "Small2",
        ),
    ]

# Discussion
last = FILTERING[-1]
first = FILTERING[0]
story += [
    P("3. Discussion", "Section2"),
    P(
        f"The median filtering time rose from {first['p50_ms']:.3f} ms "
        f"for {first['candidate_count']} candidates to "
        f"{last['p50_ms']:.3f} ms for {last['candidate_count']} candidates. "
        f"In the largest synthetic pool, {last['counts']['schedulable_workers']} "
        f"records passed worker eligibility and "
        f"{last['counts']['health_resource_admitted']} passed the subsequent "
        "health, utilisation and resource-fit gates."
    ),
    P(
        "The policy inference result is separate from candidate filtering. "
        "The policy output dimension remained four; worker count was handled "
        "by the candidate-processing pipeline rather than by expanding the "
        "policy's action space."
    ),
    P(
        "The filtering p95 figures should be interpreted cautiously. Each "
        "is calculated from seven repetitions and is therefore a descriptive "
        "sample statistic, not a reliable estimate of tail latency."
    ),
]

# Limitations
story += [
    P("4. Scope and limitations", "Section2"),
    P(
        "The benchmark is an offline microbenchmark. Node records, resource "
        "reservations, health scores and telemetry windows were generated "
        "synthetically. Although the benchmark calls the scheduler's actual "
        "worker-eligibility predicate, resource-accounting helper and "
        "worker-profiling function, it does not reproduce the complete "
        "serving environment."
    ),
    P(
        "In particular, the measurements exclude Kubernetes API requests, "
        "Redis identity lookups, Prometheus collection, real TCN inference, "
        "PostgreSQL-backed network estimation, final placement validation "
        "and Kubernetes binding. The 1,000-candidate case is not a test of "
        "a live 1,000-node cluster. No end-to-end scheduling latency is "
        "claimed."
    ),
]

# Reproducibility
story += [
    P("5. Reproducibility", "Section2"),
    P(
        "The experiment was run on Python "
        + escape(CONFIG["python"])
        + ", PyTorch "
        + escape(CONFIG["pytorch"])
        + ", NumPy "
        + escape(CONFIG["numpy"])
        + " and scikit-learn "
        + escape(CONFIG["sklearn"])
        + ". Inference used the CPU with "
        + str(CONFIG["torch_threads"])
        + " PyTorch threads. The random seed was "
        + str(CONFIG["seed"])
        + "."
    ),
    P(
        "The benchmark script, raw JSON results, CSV summary and figure are "
        "retained in the project's Experiments directory to support "
        "reproduction and review."
    ),
    Spacer(1, 2*mm),
    HRFlowable(width="100%", thickness=0.5, color=GRID),
    Spacer(1, 2*mm),
    P(
        "<b>Files:</b> "
        "benchmark_action_scaling_v2.py · "
        "action_scaling_results_v2.json · "
        "action_scaling_results_v2.csv · "
        "action_scaling_results_v2.png",
        "Small2",
    ),
]

doc = SimpleDocTemplate(
    str(PDF),
    pagesize=A4,
    rightMargin=19*mm,
    leftMargin=19*mm,
    topMargin=18*mm,
    bottomMargin=18*mm,
    title="Policy Inference and Candidate Filtering — Experiment A",
    author="Carbon-Aware Data Centre Scheduler Project",
    subject="Offline scheduler performance benchmark",
)

doc.build(
    story,
    onFirstPage=page_decoration,
    onLaterPages=page_decoration,
)

# Markdown companion, kept concise and consistent with the PDF.
md = [
    "# Policy Inference and Candidate Filtering",
    "",
    "**Experiment A · Carbon-Aware Data Centre Scheduler**  ",
    "**Classification:** Offline synthetic microbenchmark",
    "",
    "## Abstract",
    "",
    "This experiment measures inference time for the saved 11-state/4-action "
    "policy and the cost of an offline candidate-filtering pipeline. The "
    "policy was evaluated over 2,000 CPU calls. Candidate pools of 10, 100, "
    "500 and 1,000 synthetic workers were processed using the scheduler's "
    "worker-eligibility, resource-accounting and worker-profiling components. "
    "The results are component-level measurements, not end-to-end or "
    "live-cluster performance.",
    "",
    "## 1. Policy inference",
    "",
    f"- State dimension: {POLICY['state_dimension']}",
    f"- Action dimension: {POLICY['action_dimension']}",
    f"- Calls: {POLICY['iterations']}",
    f"- p50: {POLICY['p50_ms']:.5f} ms",
    f"- p95: {POLICY['p95_ms']:.5f} ms",
    f"- p99: {POLICY['p99_ms']:.5f} ms",
    f"- Checkpoint training steps: {CONFIG['training_steps']}",
    "",
    "The checkpoint reports zero training steps. The measurements therefore "
    "describe inference using the saved checkpoint, not online training.",
    "",
    "## 2. Candidate filtering",
    "",
    "| Input pool | p50 (ms) | p95 (ms) | Schedulable | Passed health/resource gates | Profiled |",
    "|---:|---:|---:|---:|---:|---:|",
]

for r in FILTERING:
    c = r["counts"]
    md.append(
        f"| {r['candidate_count']} | {r['p50_ms']:.3f} | "
        f"{r['p95_ms']:.3f} | {c['schedulable_workers']} | "
        f"{c['health_resource_admitted']} | {c['profiled_candidates']} |"
    )

md += [
    "",
    "The measured sequence used the actual scheduler worker-eligibility "
    "predicate, `resource_capacity_snapshot()`, scheduler-equivalent "
    "health/utilisation/resource-fit conditions, and "
    "`assign_worker_profiles()`. Health and telemetry inputs were synthetic.",
    "",
    "## 3. Discussion",
    "",
    f"Filtering p50 increased from {FILTERING[0]['p50_ms']:.3f} ms at "
    f"{FILTERING[0]['candidate_count']} candidates to "
    f"{FILTERING[-1]['p50_ms']:.3f} ms at "
    f"{FILTERING[-1]['candidate_count']} candidates. The policy output "
    "dimension remained four as the candidate pool increased.",
    "",
    "The filtering p95 values are based on seven repetitions and should be "
    "treated as descriptive rather than robust tail-latency estimates.",
    "",
    "## 4. Scope and limitations",
    "",
    "This was an offline microbenchmark using synthetic node records, "
    "resource reservations, health scores and telemetry windows. It did not "
    "measure Kubernetes API calls, Redis lookups, Prometheus collection, "
    "real TCN inference, PostgreSQL network estimation, final placement "
    "validation, Kubernetes binding or end-to-end scheduling latency. "
    "The 1,000-candidate case was not a live 1,000-node cluster.",
    "",
    "## 5. Reproducibility",
    "",
    f"- Python: {CONFIG['python']}",
    f"- PyTorch: {CONFIG['pytorch']}",
    f"- NumPy: {CONFIG['numpy']}",
    f"- scikit-learn: {CONFIG['sklearn']}",
    f"- PyTorch threads: {CONFIG['torch_threads']}",
    f"- Random seed: {CONFIG['seed']}",
    "",
    "Benchmark script: `benchmark_action_scaling_v2.py`. Raw results are "
    "stored in `action_scaling_results_v2.json` and "
    "`action_scaling_results_v2.csv`.",
]

MD.write_text("\n".join(md) + "\n", encoding="utf-8")

print("Updated report files:")
print(PDF)
print(MD)
print(f"Policy inference p50/p99: {POLICY['p50_ms']:.5f} / {POLICY['p99_ms']:.5f} ms")
print(
    "Filtering p50:",
    ", ".join(f"{r['p50_ms']:.3f} ms" for r in FILTERING),
)
