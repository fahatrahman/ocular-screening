"""Builds a downloadable PDF report for a single scan result -- everything on
it mirrors what's already shown on the scan detail page (prediction,
confidence, probability breakdown, both images, reliability metrics, the
disease description panel, notes), just laid out for printing/saving. No new
information beyond what scan_detail.html already renders."""
from datetime import datetime

from fpdf import FPDF

from . import config

_PRIMARY = (13, 148, 136)  # matches --color-primary
_MUTED = (95, 117, 112)    # matches --color-muted
_BORDER = (227, 235, 232)  # matches --color-border


class _ReportPDF(FPDF):
    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(*_MUTED)
        self.cell(0, 10, "Capstone project -- ocular disease screening from retinal fundus images. Not a medical diagnosis.", align="C")


def _section_title(pdf: _ReportPDF, text: str):
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(20, 30, 28)
    pdf.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*_BORDER)
    pdf.set_line_width(0.3)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)


def build_scan_report_pdf(
    scan, class_full_names: dict, class_metrics: dict, class_description: dict | None,
    model_label: str, original_path, gradcam_path,
) -> bytes:
    pdf = _ReportPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(20, 30, 28)
    pdf.cell(0, 10, "Ocular Screening -- Scan Report", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*_MUTED)
    pdf.cell(0, 6, f"Scanned {scan.created_at.strftime('%Y-%m-%d %H:%M')}  |  Model: {model_label}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Report generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", new_x="LMARGIN", new_y="NEXT")

    if scan.is_likely_non_fundus:
        _section_title(pdf, "Result: Not a fundus image")
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(40, 40, 40)
        pdf.multi_cell(0, 6, "This upload doesn't look like a retinal fundus photo. The measurements below are omitted, since they aren't meaningful for a non-fundus image.", new_x="LMARGIN", new_y="NEXT")
    else:
        class_name = class_full_names.get(scan.predicted_class, scan.predicted_class)
        _section_title(pdf, f"Result: {class_name}")
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(*_PRIMARY)
        pdf.cell(0, 7, f"Confidence: {scan.confidence * 100:.1f}%", new_x="LMARGIN", new_y="NEXT")
        if scan.is_low_confidence:
            pdf.set_font("Helvetica", "I", 10)
            pdf.set_text_color(180, 120, 0)
            pdf.multi_cell(0, 6, "Result uncertain (confidence below 60%). Consider professional consultation rather than relying on this prediction alone.", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    # images side by side
    img_y = pdf.get_y()
    img_w = (pdf.w - pdf.l_margin - pdf.r_margin - 8) / 2
    try:
        pdf.image(str(original_path), x=pdf.l_margin, y=img_y, w=img_w)
    except Exception:
        pass
    try:
        pdf.image(str(gradcam_path), x=pdf.l_margin + img_w + 8, y=img_y, w=img_w)
    except Exception:
        pass
    pdf.set_y(img_y + img_w + 2)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(*_MUTED)
    pdf.cell(img_w, 5, "Original (preprocessed)", align="C")
    pdf.cell(8, 5, "")
    pdf.cell(img_w, 5, "Grad-CAM -- where the model looked", align="C", new_x="LMARGIN", new_y="NEXT")

    if not scan.is_likely_non_fundus:
        _section_title(pdf, "Probability breakdown")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(40, 40, 40)
        for code, prob in sorted(scan.class_probabilities.items(), key=lambda kv: kv[1], reverse=True):
            label = class_full_names.get(code, code)
            pdf.cell(90, 6, label)
            bar_x = pdf.get_x()
            bar_w = 60
            pdf.set_draw_color(*_BORDER)
            pdf.set_fill_color(*_BORDER)
            pdf.rect(bar_x, pdf.get_y() + 1, bar_w, 3, style="F")
            pdf.set_fill_color(*_PRIMARY)
            pdf.rect(bar_x, pdf.get_y() + 1, bar_w * prob, 3, style="F")
            pdf.set_x(bar_x + bar_w + 4)
            pdf.cell(0, 6, f"{prob * 100:.1f}%", new_x="LMARGIN", new_y="NEXT")

        if class_description:
            class_name = class_full_names.get(scan.predicted_class, scan.predicted_class)
            _section_title(pdf, f"About {class_name}")
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(40, 40, 40)
            pdf.multi_cell(0, 5.5, class_description["description"], new_x="LMARGIN", new_y="NEXT")
            if class_description.get("symptoms"):
                pdf.ln(2)
                pdf.set_font("Helvetica", "B", 10)
                pdf.cell(0, 6, "Commonly associated symptoms:", new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", "", 10)
                symptom_lines = "\n".join(f"    - {symptom}" for symptom in class_description["symptoms"])
                pdf.multi_cell(0, 5.5, symptom_lines, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "I", 8)
            pdf.set_text_color(*_MUTED)
            pdf.ln(1)
            pdf.multi_cell(0, 5, "General information only -- not a diagnosis. Consult an eye care professional for medical advice.", new_x="LMARGIN", new_y="NEXT")

        if class_metrics:
            class_name = class_full_names.get(scan.predicted_class, scan.predicted_class)
            _section_title(pdf, "How reliable is this prediction, historically?")
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(40, 40, 40)
            pdf.multi_cell(0, 5.5, f"On the held-out test set, this model's measured performance specifically for {class_name} was:", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            metric_lines = "\n".join((
                f"    - Precision: {class_metrics['precision'] * 100:.1f}%",
                f"    - Recall: {class_metrics['recall'] * 100:.1f}%",
                f"    - F1-score: {class_metrics['f1'] * 100:.1f}%",
                f"    - Based on {class_metrics['support']} test-set examples of this class",
            ))
            pdf.multi_cell(0, 5.5, metric_lines, new_x="LMARGIN", new_y="NEXT")

    if scan.notes:
        _section_title(pdf, "Notes")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(40, 40, 40)
        pdf.multi_cell(0, 5.5, scan.notes, new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
