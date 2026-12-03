"""One-page executive PDF report generator using ReportLab for DataSaarthi AI.

Includes title banner, dataset profile, KPI strip, evidence-backed findings,
data quality warnings, limitations, and a crisp native ReportLab vector chart.
Designed to stay strictly on 1 page without external browser/kaleido dependencies.
"""

from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.insights import InsightBundle
from src.narrative import NarrativeReport
from src.profiler import DatasetProfile

NAVY = colors.HexColor("#0F172A")
BLUE = colors.HexColor("#2563EB")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#CBD5E1")
LIGHT_BG = colors.HexColor("#F8FAFC")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_BORDER = colors.HexColor("#F59E0B")


def _truncate(text: str, max_len: int = 165) -> str:
    clean = " ".join(str(text).split())
    return clean if len(clean) <= max_len else clean[: max_len - 3].rstrip() + "..."


def _build_vector_chart(insights: InsightBundle, width: float = 490, height: float = 148) -> Drawing | None:
    """Create a crisp ReportLab vector bar chart (top categories) or line chart (monthly trend)."""
    if not insights.category_summary_df.empty and insights.primary_category and insights.primary_metric:
        top_df = insights.category_summary_df.head(6).copy()
        labels = [str(v)[:14] for v in top_df[insights.primary_category].tolist()]
        values = [float(v) for v in top_df["total"].tolist()]
        if not values:
            return None

        drawing = Drawing(width, height)
        drawing.add(
            String(
                8,
                height - 14,
                f"Top {insights.primary_category.replace('_', ' ').title()} by {insights.primary_metric.replace('_', ' ').title()} (Sum)",
                fontName="Helvetica-Bold",
                fontSize=9,
                fillColor=NAVY,
            )
        )
        chart = VerticalBarChart()
        chart.x = 52
        chart.y = 26
        chart.width = width - 70
        chart.height = height - 48
        chart.data = [values]
        chart.categoryAxis.categoryNames = labels
        chart.categoryAxis.labels.fontName = "Helvetica"
        chart.categoryAxis.labels.fontSize = 7.5
        chart.categoryAxis.labels.boxAnchor = "n"
        chart.valueAxis.labels.fontName = "Helvetica"
        chart.valueAxis.labels.fontSize = 7.5
        chart.valueAxis.valueMin = min(0.0, min(values) * 1.1)
        chart.valueAxis.valueMax = max(values) * 1.15 if max(values) > 0 else 10.0
        chart.bars[0].fillColor = BLUE
        chart.bars[0].strokeColor = BLUE
        chart.strokeColor = BORDER
        drawing.add(chart)
        return drawing

    if insights.period_comparison is not None:
        mdf = insights.period_comparison.monthly_df
        if len(mdf) < 2:
            return None
        pts = [(float(i), float(v)) for i, v in enumerate(mdf["value"].tolist())]
        drawing = Drawing(width, height)
        drawing.add(
            String(
                8,
                height - 14,
                f"Monthly Trend: {insights.period_comparison.metric_col.replace('_', ' ').title()}",
                fontName="Helvetica-Bold",
                fontSize=9,
                fillColor=NAVY,
            )
        )
        lp = LinePlot()
        lp.x = 52
        lp.y = 24
        lp.width = width - 70
        lp.height = height - 46
        lp.data = [pts]
        lp.lines[0].strokeColor = BLUE
        lp.lines[0].strokeWidth = 2
        lp.xValueAxis.labels.fontSize = 7
        lp.yValueAxis.labels.fontSize = 7
        drawing.add(lp)
        return drawing

    return None


def generate_one_page_pdf(
    dataset_name: str,
    filtered_df: pd.DataFrame,
    total_unfiltered_rows: int,
    profile: DatasetProfile,
    insights: InsightBundle,
    narrative: NarrativeReport,
    active_filters: list[str] | None = None,
    is_synthetic: bool = False,
) -> bytes:
    """Generate a polished, strictly 1-page executive PDF brief and return bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.48 * inch,
        rightMargin=0.48 * inch,
        topMargin=0.42 * inch,
        bottomMargin=0.38 * inch,
        title=f"DataSaarthi AI Report — {dataset_name}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "BannerTitle", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=15, leading=18, textColor=colors.white,
    )
    subtitle_style = ParagraphStyle(
        "BannerSub", parent=styles["Normal"], fontName="Helvetica",
        fontSize=8.5, leading=11, textColor=colors.HexColor("#CBD5E1"),
    )
    section_style = ParagraphStyle(
        "SectionH", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=10, leading=13, textColor=NAVY, spaceBefore=6, spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "BodyTxt", parent=styles["Normal"], fontName="Helvetica",
        fontSize=8.4, leading=11.4, textColor=SLATE, spaceAfter=2.5,
    )
    kpi_label_style = ParagraphStyle(
        "KpiLbl", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=7.2, leading=9, textColor=MUTED,
    )
    kpi_val_style = ParagraphStyle(
        "KpiVal", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=11.5, leading=14, textColor=NAVY,
    )
    footer_style = ParagraphStyle(
        "Footer", parent=styles["Normal"], fontName="Helvetica",
        fontSize=7.2, leading=9.5, textColor=MUTED,
    )

    usable_w = letter[0] - 0.96 * inch
    story: list = []

    # 1. Header Banner
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    synth_tag = " [SYNTHETIC DEMO]" if is_synthetic else ""
    banner = Table(
        [
            [
                Paragraph(f"DataSaarthi AI — Executive Data Story", title_style),
            ],
            [
                Paragraph(
                    escape(f"Dataset: {dataset_name}{synth_tag}  |  Generated: {stamp}"),
                    subtitle_style,
                )
            ],
        ],
        colWidths=[usable_w],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (0, 0), 9),
                ("BOTTOMPADDING", (0, 0), (0, 0), 2),
                ("TOPPADDING", (0, 1), (0, 1), 0),
                ("BOTTOMPADDING", (0, 1), (0, 1), 8),
                ("LINEBELOW", (0, 1), (-1, 1), 2.5, BLUE),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 7))

    # 2. KPI Strip (4 tiles)
    metric_name = insights.primary_metric or "Primary Metric"
    metric_total_str = (
        f"{insights.kpis['metric_total']:,.2f}"
        if insights.kpis.get("metric_total") is not None
        else "N/A"
    )
    metric_mean_str = (
        f"{insights.kpis['metric_mean']:,.2f}"
        if insights.kpis.get("metric_mean") is not None
        else "N/A"
    )
    kpi_data = [
        [
            Paragraph("ROWS (FILTERED / TOTAL)", kpi_label_style),
            Paragraph(escape(f"TOTAL {metric_name.upper()[:16]}"), kpi_label_style),
            Paragraph(escape(f"MEAN {metric_name.upper()[:16]}"), kpi_label_style),
            Paragraph("MISSING / DUPLICATES", kpi_label_style),
        ],
        [
            Paragraph(f"{len(filtered_df):,} / {total_unfiltered_rows:,}", kpi_val_style),
            Paragraph(metric_total_str, kpi_val_style),
            Paragraph(metric_mean_str, kpi_val_style),
            Paragraph(f"{profile.total_missing_pct:.1f}% / {profile.duplicate_rows}", kpi_val_style),
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[usable_w / 4.0] * 4)
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, 0), 5),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 1),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 5))

    # 3. Scope & Dataset Profile
    story.append(Paragraph("Dataset Profile & Active Scope", section_style))
    profile_line = (
        f"{narrative.scope_note} Columns detected: {len(profile.numeric_cols)} numeric, "
        f"{len(profile.categorical_cols)} categorical, {len(profile.date_cols)} date, "
        f"{len(profile.boolean_cols)} boolean, {len(profile.text_cols)} text."
    )
    story.append(Paragraph(escape(_truncate(profile_line, 260)), body_style))

    # 4. Key Evidence-Backed Findings (max 4 concise bullets)
    story.append(Paragraph("Evidence-Backed Key Findings", section_style))
    for bullet in narrative.executive_bullets[:4]:
        plain = bullet.replace("**", "")
        story.append(Paragraph(f"• {escape(_truncate(plain, 210))}", body_style))

    # 5. Native ReportLab Vector Chart
    chart_drawing = _build_vector_chart(insights, width=usable_w, height=150)
    if chart_drawing is not None:
        story.append(Spacer(1, 5))
        story.append(chart_drawing)

    # 6. Data Quality Warnings Box (max 4 concise items)
    story.append(Spacer(1, 5))
    story.append(Paragraph("Data Quality Warnings & Limitations", section_style))
    warnings_list = profile.quality_warnings[:3]
    if not warnings_list:
        warnings_list = ["No critical data quality anomalies detected in the filtered view."]
    combined_notes = warnings_list + narrative.limitations[:2]

    warn_paragraphs = [
        [Paragraph(f"• {escape(_truncate(item, 175))}", body_style)]
        for item in combined_notes[:5]
    ]
    warn_box = Table(warn_paragraphs, colWidths=[usable_w])
    warn_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, WARN_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(warn_box)
    story.append(Spacer(1, 6))

    # 7. Footer
    story.append(
        Paragraph(
            "Generated locally by DataSaarthi AI (No-Code Data Storyteller). All metrics are computed deterministically from the active filtered table; missing values are never silently converted to zero, and correlations do not imply causation.",
            footer_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
